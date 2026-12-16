"""将检索单元桥接到现有入库契约，结构化证据通过ID引用。"""

from __future__ import annotations

import json
from dataclasses import asdict

from knowledge.ingestion.contracts import ParseResult, ParsedChunk

from .contracts import FigureBlock, ProcessingResult
from .adjacency import unit_links


def to_parse_result(result: ProcessingResult) -> ParseResult:
    """保留既有来源字段；列表引用编码为JSON字符串，避免标量过滤丢失。"""
    document = result.document
    chunks = []
    by_id = {b.info.block_id: b for b in document.blocks}
    links = unit_links(result)
    for unit in result.units:
        doc_type = (
            "table"
            if unit.purpose in {"table_overview", "table_rows"}
            else ("image" if unit.purpose == "figure" else "text")
        )
        metadata = {
            "document_id": unit.document_id,
            "block_ids_json": json.dumps(unit.block_ids, ensure_ascii=False),
            "context_text_ids_json": json.dumps(
                unit.context.text_ids, ensure_ascii=False
            ),
            "context_title_ids_json": json.dumps(
                unit.context.title_ids, ensure_ascii=False
            ),
            "context_layout_ids_json": json.dumps(unit.context.layout_ids, ensure_ascii=False),
            "context_source_pages_json": json.dumps(unit.context_source_pages),
            "asset_ids_json": json.dumps(unit.asset_ids, ensure_ascii=False),
            "entry_role": unit.purpose,
            "role": unit.role,
            # 统一由完整Block序列生成关系，禁止后续按剩余Chunk猜测邻接。
            "reading_order_reliable": False,
            **links[unit.unit_id],
        }
        owners = [by_id[i].info for i in unit.block_ids]
        visual = [by_id[i].vision for i in unit.block_ids
                  if isinstance(by_id[i], FigureBlock) and by_id[i].vision is not None]
        if visual:
            metadata.update(vision_enhanced=True, vision_generated=unit.content.startswith("【视觉模型生成"),
                            vision_model=visual[0].model,
                            vision_prompt_version=visual[0].prompt_version)
        context_links = [asdict(link) for i in unit.block_ids if isinstance(by_id[i], FigureBlock)
                         for link in by_id[i].context_links]
        if context_links:
            metadata["figure_context_links_json"] = json.dumps(context_links, ensure_ascii=False)
        metadata["quality_state"] = "uncertain" if any(i.quality_state == "uncertain" for i in owners) else "usable"
        metadata["quality_reasons_json"] = json.dumps(
            tuple(dict.fromkeys(reason for i in owners for reason in i.quality_reasons)), ensure_ascii=False,
        )
        if document.industry is not None:
            metadata["industry"] = document.industry
        if document.parser_version is not None:
            metadata["parser_version"] = document.parser_version
        if unit.row_range is not None:
            metadata.update(row_start=unit.row_range[0], row_end=unit.row_range[1])
        chunks.append(
            ParsedChunk(
                content=unit.content,
                source_file=document.source_file,
                source_page=unit.source_pages[0] if unit.source_pages else None,
                source_pages=unit.source_pages,
                chunk_id=unit.unit_id,
                doc_type=doc_type,
                parser_name=document.parser_name,
                parser_version=document.parser_version,
                metadata=metadata,
            )
        )
    return ParseResult(
        source_file=document.source_file,
        parser_name=document.parser_name,
        chunks=tuple(chunks),
        warnings=document.warnings
        + tuple(
            f"{issue.block_id}: {issue.code}: {issue.message}"
            for issue in result.issues
        ),
    )
