"""受命中页约束的图表目录和图像读取，不依赖建库内部类型。"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
import re
from typing import Any

from knowledge.contracts import (
    DocumentScope,
    FigureEvidence,
    KnowledgeValidationError,
    PageEvidence,
    PageContent,
    StoredChunk,
)
from knowledge.foundation.document_artifacts import FIGURE_NOISE_PREFIX, read_document
from knowledge.foundation.pdf_images import PdfCropRef
from knowledge.rag.infrastructure.image_rendering import ImageRenderService
from knowledge.settings import ImageEvidenceSettings
from knowledge.rag.scope import ScopeResolver, evidence_anchor


def page_blocks(
    anchor: StoredChunk, document: dict, kind: str | None = None
) -> list[dict]:
    """只授权命中条目已有的页，不接受用户传入文件或任意页码。"""
    metadata = anchor.metadata
    if document.get("source_file") != metadata.source_file:
        raise ValueError("证据来源与命中来源不一致")
    pages = set(
        metadata.source_pages
        or ((metadata.source_page,) if metadata.source_page else ())
    )
    if not pages or len(pages) > 5:
        raise KnowledgeValidationError("命中来源页缺失或过宽，请重新检索到具体页面")
    result = []
    for block in document.get("blocks", []):
        info = block.get("info", {})
        owned = {r["page"] for r in info.get("regions", [])}
        if (
            block.get("kind") in ({kind} if kind else {"figure", "table"})
            and info.get("document_id") == document["document_id"]
            and info.get("role") not in {"toc", "furniture"}
            and info.get("quality_state", "usable") in {"usable", "uncertain"}
            and not (block.get("kind") == "figure" and any(
                i.startswith(FIGURE_NOISE_PREFIX) for i in info.get("issues", [])
            ))
            and owned
            and owned <= pages
        ):
            result.append(block)
    return result


def context_text(block: dict, document: dict) -> str:
    by_id = {b["info"]["block_id"]: b for b in document.get("blocks", [])}
    lines, seen = [], set()
    context = block.get("context", {})
    layout_ids = set(context.get("layout_ids", []))
    links = list(block.get("context_links", []))
    links.extend(
        {"text_id": i, "relation": "title", "method": "layout" if i in layout_ids else "native"}
        for i in context.get("title_ids", [])
    )
    links.extend(
        {"text_id": i, "relation": "note", "method": "layout" if i in layout_ids else "native"}
        for i in context.get("text_ids", [])
    )
    for link in links:
        identifier = link["text_id"]
        text = by_id.get(identifier, {})
        if identifier in seen or text.get("kind") != "text":
            continue
        seen.add(identifier)
        label = "版面关联待核验" if link.get("method") == "layout" else "原文关联"
        lines.append(
            f"[{link.get('relation', 'note')}，{label}] {text.get('text', '')}"
        )
    ocr = "\n".join(s.get("text", "") for s in block.get("ocr_spans", []))
    return (
        "\n".join(lines)[:1200]
        + ("\n[原始OCR，可能存在识别误差]\n" + ocr[:800] if ocr else "")
    )[:2000]


def descriptor(block: dict, document: dict) -> PageEvidence:
    by_id = {b["info"]["block_id"]: b for b in document.get("blocks", [])}
    titles = [
        by_id.get(i, {}).get("text", "")
        for i in block.get("context", {}).get("title_ids", [])
    ]
    if not any(titles):
        titles = [
            by_id.get(link["text_id"], {}).get("text", "")
            for link in block.get("context_links", [])
            if link.get("relation") == "title"
        ]
    return PageEvidence(
        block["info"]["block_id"],
        block["kind"],
        document["source_file"],
        tuple(sorted({r["page"] for r in block["info"]["regions"]})),
        " / ".join(filter(None, titles))[:500],
        block["info"].get("quality_state", "usable"),
        block.get("row_count"),
        block.get("column_count"),
        " | ".join(
            c.get("text", "")
            for c in block.get("cells", [])
            if c.get("column_header") is True
        )[:500],
        " | ".join(
            dict.fromkeys(
                c.get("text", "")
                for c in block.get("cells", [])
                if c.get("column_start") == 0
                and c.get("column_end") == 1
                and c.get("column_header") is not True
            )
        )[:500],
    )


def scoped_context_document(anchor: StoredChunk, document: dict) -> dict:
    """严格页模式的题注、图例及关联文字也不得来自范围外。"""
    if not anchor.chunk_id.startswith("page_scope:") or not DocumentScope.from_anchor(anchor.chunk_id).strict_pages:
        return document
    allowed = set(anchor.metadata.source_pages)
    return {**document, "blocks": [b for b in document.get("blocks", [])
        if {r["page"] for r in b.get("info", {}).get("regions", [])}
        and {r["page"] for r in b["info"]["regions"]} <= allowed]}


class PageEvidenceReader:
    def __init__(
        self, *, corpus: Any, root: str | Path,
        source_root: str | Path | None = None,
        image_config: ImageEvidenceSettings | None = None,
        scope_resolver: ScopeResolver | None = None,
    ) -> None:
        self._corpus = corpus
        self._root = Path(root).resolve()
        self._scope_resolver = scope_resolver
        self._images = ImageRenderService(image_config or ImageEvidenceSettings(), source_root=source_root)

    async def _anchor(self, anchor_chunk_id: str):
        if (
            not isinstance(anchor_chunk_id, str)
            or not anchor_chunk_id.strip()
            or len(anchor_chunk_id) > 1024
        ):
            raise KnowledgeValidationError("anchor_chunk_id无效")
        if anchor_chunk_id.startswith(("table_evidence_", "figure_evidence_", "page_evidence_")):
            raise KnowledgeValidationError(
                "这是临时证据ID，请使用结果里的原始anchor_chunk_id"
            )
        anchor = await evidence_anchor(self._corpus, anchor_chunk_id, self._scope_resolver)
        if anchor is None or not anchor.metadata.get("document_id"):
            return None
        return anchor

    async def list(self, anchor_chunk_id: str) -> tuple[PageEvidence, ...]:
        anchor = await self._anchor(anchor_chunk_id)
        if anchor is None:
            return ()
        return await asyncio.to_thread(self._list, anchor)

    def _list(self, anchor):
        document = read_document(self._root, anchor.metadata["document_id"])
        blocks = page_blocks(anchor, document)
        if len(blocks) > 32:
            raise KnowledgeValidationError("页内图表过多，请检索到更具体的页面")
        context_document = scoped_context_document(anchor, document)
        return tuple(descriptor(b, context_document) for b in blocks)

    async def read_page(self, anchor_chunk_id: str, *, offset: int = 0, max_chars: int = 4000) -> PageContent | None:
        if (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
                or isinstance(max_chars, bool) or not isinstance(max_chars, int) or not 512 <= max_chars <= 16000):
            raise KnowledgeValidationError("页内容偏移或读取预算无效")
        anchor = await self._anchor(anchor_chunk_id)
        if anchor is None:
            return None
        return await asyncio.to_thread(self._read_page, anchor, offset, max_chars)

    def _read_page(self, anchor, offset, max_chars):
        from knowledge.rag.infrastructure.table_evidence import _render

        document = read_document(self._root, anchor.metadata["document_id"])
        pages = set(anchor.metadata.source_pages or (anchor.metadata.source_page,))
        if not pages or len(pages) > 5 or None in pages:
            raise KnowledgeValidationError("页内容读取须定位连续1至5页")
        if document.get("page_count") and max(pages) > document["page_count"]:
            raise KnowledgeValidationError("指定页码超过文档页数")
        charts = page_blocks(anchor, document)
        if len(charts) > 32:
            raise KnowledgeValidationError("页内图表过多，请定位更具体的页面")
        parts, issues = [], []
        for block in document.get("blocks", []):
            info = block.get("info", {})
            owned = {r["page"] for r in info.get("regions", [])}
            if not owned or not owned <= pages:
                continue
            label = "、".join(map(str, sorted(owned)))
            if info.get("quality_state") != "usable":
                issues.append("parsed_blocks_need_verification")
            if block.get("kind") == "text":
                parts.append(f"[第{label}页原始解析文字]\n" + block.get("text", ""))
            elif block.get("kind") == "table":
                evidence = _render(document, block, anchor.chunk_id, 0, None,
                                   max(4000, 2 * len(json.dumps(block, ensure_ascii=False))))
                parts.append(f"[第{label}页表格]\n" + evidence.content)
                issues.extend(evidence.issues)
            elif block.get("kind") == "figure":
                parts.append(f"[第{label}页图片：仅列目录，尚未读取原图]")
                issues.append("images_not_loaded")
        content = "\n\n".join(parts)
        if offset > len(content):
            raise KnowledgeValidationError("offset超过当前页面内容长度")
        end = min(offset + max_chars, len(content))
        if not content:
            issues.append("no_parsed_content")
        context_document = scoped_context_document(anchor, document)
        return PageContent(anchor.chunk_id, document["source_file"], tuple(sorted(pages)),
                           content[offset:end], tuple(descriptor(b, context_document) for b in charts),
                           end if end < len(content) else None, tuple(dict.fromkeys(issues)))

    async def figure(
        self, anchor_chunk_id: str, figure_block_id: str
    ) -> FigureEvidence | None:
        anchor = await self._anchor(anchor_chunk_id)
        if anchor is None:
            return None
        document, block, asset = await asyncio.to_thread(self._target, anchor, figure_block_id)
        if asset.get("kind") == "pdf_crop_v1":
            reference = PdfCropRef.from_dict(asset)
            reference.validate()
            source = document.get("source_pdf") or {}
            if (reference.relative_path != source.get("relative_path")
                    or reference.source_sha256 != source.get("sha256")
                    or reference.source_size_bytes != source.get("size_bytes")):
                raise ValueError("裁剪引用与文档来源不一致")
            view = block.get("context_view") or {}
            regions = [view["region"]] if view else block["info"]["regions"]
            if not any(reference.page == r.get("page") and reference.bbox == tuple(r.get("bbox") or ())
                       for r in regions):
                raise ValueError("裁剪引用与图块坐标不一致")
            raw = await self._images.render(reference)
            asset_id, digest, media_type = reference.asset_id, hashlib.sha256(raw).hexdigest(), "image/png"
        else:
            raw = await asyncio.to_thread(self._saved_image, asset)
            asset_id, digest, media_type = asset["asset_id"], asset["sha256"], asset["media_type"]
        context_document = scoped_context_document(anchor, document)
        return FigureEvidence(
            anchor.chunk_id, document["document_id"], figure_block_id,
            document["source_file"],
            tuple(sorted({r["page"] for r in block["info"]["regions"]})),
            asset_id, digest, media_type, base64.b64encode(raw).decode("ascii"),
            context_text(block, context_document), block["info"].get("quality_state", "usable"),
        )

    def _target(self, anchor, identifier):
        document = read_document(self._root, anchor.metadata["document_id"])
        block = next(
            (
                b
                for b in page_blocks(anchor, document, "figure")
                if b["info"]["block_id"] == identifier
            ),
            None,
        )
        if block is None:
            raise KnowledgeValidationError("目标图片不属于该命中页内的可读证据")
        view = block.get("context_view") or {}
        if view and view.get("region", {}).get("page") not in {
            r["page"] for r in block["info"]["regions"]
        }:
            raise ValueError("图像阅读视图与来源页不一致")
        asset = view.get("asset") or block.get("asset")
        if not asset:
            raise KnowledgeValidationError("该图片没有可读图像资产")
        return document, block, asset

    def _saved_image(self, asset):
        digest = asset.get("sha256", "")
        suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(
            asset.get("media_type")
        )
        if (
            not suffix
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or asset.get("storage_key") != f"assets/{digest}{suffix}"
        ):
            raise ValueError("保存的图像资产引用无效")
        path = (self._root / asset["storage_key"]).resolve()
        if not path.is_relative_to(self._root) or path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("图像路径或大小无效")
        with path.open("rb") as stream:
            raw = stream.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("图像内容与来源指纹不一致")
        from PIL import Image

        with Image.open(BytesIO(raw)) as image:
            if (
                image.format
                != {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}[
                    asset["media_type"]
                ]
                or image.width * image.height > 24_000_000
            ):
                raise ValueError("图像格式或像素过大")
            image.verify()
        return raw

    async def close(self) -> None:
        await self._images.close()
