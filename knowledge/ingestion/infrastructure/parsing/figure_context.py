"""在原PDF上生成图表上下文视图，原始图块及坐标保持不变。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import unicodedata

from knowledge.ingestion.document_processing import (
    FigureBlock, FigureContextView, JsonDocumentStore, ParsedDocument, RelatedContext, SourceRegion, TextBlock,
)
from knowledge.ingestion.document_processing.figure_context import associate_chart_context, associate_figure_context, caption_parts, context_view_region, repair_figure_context
from knowledge.ingestion.document_processing.noise import annotate_noise, suppression_reason
from knowledge.ingestion.document_processing.figure_policy import annotate_figure_noise

from .document_support import crop_preview, fitz_region
from .figure_signals import annotate_pdf_figure_signals


def _flat(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC",text).split())


def _split_captions(document: ParsedDocument, pdf) -> ParsedDocument:
    """仅在原PDF字符能逐字验证全部片段时恢复独立图题坐标。"""
    replacements, additions = {}, {}
    for block in document.blocks:
        if not isinstance(block,TextBlock) or len(block.info.regions)!=1 or block.info.regions[0].bbox is None:
            continue
        parts=caption_parts(block.text)
        if len(parts)<2 or block.info.quality_state!="usable":
            continue
        origin=block.info.regions[0]
        page=pdf[origin.page-1]
        chars=[]
        for native in page.get_text("rawdict",flags=1).get("blocks",[]):
            for line in native.get("lines",[]):
                for span in line.get("spans",[]):
                    for char in span.get("chars",[]):
                        region=fitz_region(page,origin.page,char["bbox"])
                        if region.bbox is None:
                            continue
                        x0,y0,x1,y1=region.bbox
                        ox0,oy0,ox1,oy1=origin.bbox
                        if ox0-.008<=(x0+x1)/2<=ox1+.008 and oy0-.008<=(y0+y1)/2<=oy1+.008 and _flat(char["c"]):
                            chars.append((_flat(char["c"]),region.bbox))
        rows=[]
        for item in sorted(chars,key=lambda c:(c[1][1]+c[1][3])/2):
            center=(item[1][1]+item[1][3])/2
            if not rows or abs(center-rows[-1][0])>.012:
                rows.append((center,[]))
            rows[-1][1].append(item)
        ordered=[c for _,row in rows for c in sorted(row,key=lambda c:c[1][0])]
        flat="".join(c[0] for c in ordered)
        positions=[box for value,box in ordered for _ in value]
        fragments=[]
        for index,part in enumerate(parts):
            key=_flat(part)
            if flat.count(key)!=1:
                break
            offset=flat.index(key)
            boxes=positions[offset:offset+len(key)]
            region=SourceRegion(origin.page,(min(b[0] for b in boxes),min(b[1] for b in boxes),
                                             max(b[2] for b in boxes),max(b[3] for b in boxes)))
            info=replace(block.info,block_id=f"{block.info.block_id}::caption_{index+1}",regions=(region,),role="caption",
                         issues=(*block.info.issues,f"caption_fragment:{block.info.block_id}"))
            fragments.append(TextBlock(info,part))
        else:
            additions[block.info.block_id]=fragments
            replacements[block.info.block_id]=True
    if not additions:
        return document
    blocks=[]
    for block in document.blocks:
        if isinstance(block,FigureBlock):
            block=replace(block,context=RelatedContext(
                tuple(i for i in block.context.text_ids if i not in replacements),
                tuple(i for i in block.context.title_ids if i not in replacements),
                tuple(i for i in block.context.layout_ids if i not in replacements)),
                context_links=tuple(link for link in block.context_links if link.text_id not in replacements))
        blocks.append(block)
        blocks.extend(additions.get(block.info.block_id,()))
    result=replace(document,blocks=tuple(blocks))
    result.validate()
    return result


async def enrich_figure_context(
    document: ParsedDocument, store: JsonDocumentStore, *, block_ids: set[str] | None = None,
) -> ParsedDocument:
    return await asyncio.to_thread(_complete, document, store, block_ids)


def _complete(document: ParsedDocument, store: JsonDocumentStore, block_ids: set[str] | None) -> ParsedDocument:
    import fitz

    document = annotate_figure_noise(annotate_noise(repair_figure_context(document)))
    if not any(isinstance(b,FigureBlock) for b in document.blocks):
        return associate_chart_context(document)
    try:
        if document.source_pdf is None:
            raise ValueError("missing source")
        path = store.resolve_source_pdf(document.source_pdf)
        with fitz.open(path) as pdf:
            document = annotate_figure_noise(annotate_pdf_figure_signals(document, pdf))
            document = associate_chart_context(associate_figure_context(_split_captions(document,pdf)))
            document = annotate_figure_noise(document)
            plans = {b.info.block_id: context_view_region(document,b) for b in document.blocks if isinstance(b,FigureBlock)
                     and not suppression_reason(b) and b.info.role not in {"furniture", "toc"}
                     and b.info.quality_state != "excluded"
                     and (block_ids is None or b.info.block_id in block_ids)}
            blocks = []
            for block in document.blocks:
                plan = plans.get(block.info.block_id)
                if plan is not None:
                    region, ids, boundary_ids = plan
                    asset = crop_preview(pdf[region.page - 1], region, store)
                    if asset is not None:
                        block = replace(block, context_view=FigureContextView(asset, region, ids, boundary_ids))
                blocks.append(block)
    except (OSError, ValueError, RuntimeError):
        return replace(associate_chart_context(associate_figure_context(document)), warnings=(*document.warnings, "figure_context:view_unavailable"))
    result = replace(document, blocks=tuple(blocks))
    result.validate()
    return result
