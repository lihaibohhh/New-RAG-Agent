"""由原始Block边界生成检索入口引用，不从剩余Chunk猜测邻接。"""

from __future__ import annotations

import json

from .contracts import FigureBlock, ProcessingResult, TableBlock, TextBlock
from .noise import suppression_reason


def unit_links(result: ProcessingResult) -> dict[str, dict]:
    blocks = result.document.blocks
    positions = {b.info.block_id: i for i, b in enumerate(blocks)}
    by_id = {b.info.block_id: b for b in blocks}
    sections = {}
    section = f"root:{result.document.document_id}"
    for block in blocks:
        if block.info.role == "heading" and not suppression_reason(block):
            section = block.info.block_id
        sections[block.info.block_id] = section
    links = {
        u.unit_id: {"adjacency_version": 3, "section_id": sections[u.block_ids[0]]}
        for u in result.units
    }

    def reliable(block):
        return bool(block.info.regions) and not any(
            code in block.info.issues
            for code in ("reading_order_unavailable", "missing_bbox")
        )

    def text(unit):
        return (unit.purpose == "text"
                and unit.role not in {"heading", "caption", "toc", "furniture"}
                and all(by_id[i].info.quality_state == "usable" for i in unit.block_ids))

    def margin(block):
        return (isinstance(block, TextBlock) and reliable(block)
                and block.info.quality_state == "usable"
                and (block.info.role == "furniture"
                     or suppression_reason(block) == "repeated_margin"))

    for left, right in zip(result.units, result.units[1:]):
        if not text(left) or not text(right):
            continue
        left_end, right_start = positions[left.block_ids[-1]], positions[right.block_ids[0]]
        if not all(reliable(by_id[i]) for i in (*left.block_ids, *right.block_ids)):
            continue
        if (
            right_start >= left_end
            and all(margin(b) for b in blocks[left_end + 1:right_start])
            and sections[left.block_ids[-1]] == sections[right.block_ids[0]]
            and left.source_pages and right.source_pages
            and 0 <= min(right.source_pages) - max(left.source_pages) <= 1
        ):
            links[left.unit_id]["next_chunk_id"] = right.unit_id
            links[right.unit_id]["previous_chunk_id"] = left.unit_id

    # 只给最贴近表格的正文单元建立引用，正文内部切片仍由上面的邻接连接。
    owners: dict[str, list] = {}
    for unit in result.units:
        if unit.purpose == "text":
            for identifier in unit.block_ids:
                owners.setdefault(identifier, []).append(unit)
    tables: dict[str, list[str]] = {}
    for index, block in enumerate(blocks):
        if (not isinstance(block, TableBlock) or block.info.role in {"toc", "furniture"}
                or block.info.quality_state == "excluded" or block.structure_uncertain):
            continue
        if not reliable(block):
            continue
        pages = {r.page for r in block.info.regions}
        for offset in (-1, 1):
            adjacent = index + offset
            while 0 <= adjacent < len(blocks) and margin(blocks[adjacent]):
                adjacent += offset
            if not 0 <= adjacent < len(blocks):
                continue
            candidate = blocks[adjacent]
            units = owners.get(candidate.info.block_id, [])
            if not units or not reliable(candidate):
                continue
            if (candidate.info.quality_state != "usable"
                    or sections[candidate.info.block_id] != sections[block.info.block_id]):
                continue
            if {r.page for r in candidate.info.regions} != pages or len(pages) != 1:
                continue
            unit = units[-1] if offset == -1 else units[0]
            tables.setdefault(unit.unit_id, []).append(block.info.block_id)
    for identifier, references in tables.items():
        links[identifier]["adjacent_table_block_ids_json"] = json.dumps(
            references, ensure_ascii=False
        )
    # 题注必须唯一归属；章节可共享，但不据此自动扩展到整页或多张图表。
    title_owners: dict[str, set[str]] = {}
    evidence_units: dict[str, list[str]] = {}
    for block in blocks:
        if (not isinstance(block, (TableBlock, FigureBlock))
                or block.info.role in {"toc", "furniture"} or block.info.quality_state == "excluded"):
            continue
        for identifier in block.context.title_ids:
            title_owners.setdefault(identifier, set()).add(block.info.block_id)
    for unit in result.units:
        if unit.purpose in {"table_rows", "figure"} and len(unit.block_ids) == 1:
            evidence_units.setdefault(unit.block_ids[0], []).append(unit.unit_id)
    for unit in result.units:
        if unit.purpose != "text" or not unit.block_ids:
            continue
        owners = [title_owners.get(i, set()) for i in unit.block_ids]
        if any(len(o) != 1 for o in owners) or len(set.union(*owners)) != 1:
            continue
        owner = next(iter(owners[0]))
        identifiers = evidence_units.get(owner, [])
        if identifiers and len(identifiers) <= 32:
            links[unit.unit_id].update(
                linked_evidence_version=1,
                linked_evidence_block_id=owner,
                linked_evidence_chunk_ids_json=json.dumps(identifiers),
            )
    return links
