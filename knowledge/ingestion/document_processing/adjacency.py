"""由原始Block边界生成检索入口引用，不从剩余Chunk猜测邻接。"""

from __future__ import annotations

import json

from .contracts import ProcessingResult, TableBlock


def unit_links(result: ProcessingResult) -> dict[str, dict]:
    blocks = result.document.blocks
    positions = {b.info.block_id: i for i, b in enumerate(blocks)}
    by_id = {b.info.block_id: b for b in blocks}
    links = {u.unit_id: {"adjacency_version": 2} for u in result.units}

    def reliable(block):
        return bool(block.info.regions) and not any(
            code in block.info.issues
            for code in ("reading_order_unavailable", "missing_bbox")
        )

    def text(unit):
        return unit.purpose == "text" and unit.role not in {"heading", "toc", "furniture"}

    for left, right in zip(result.units, result.units[1:]):
        if not text(left) or not text(right):
            continue
        left_end, right_start = positions[left.block_ids[-1]], positions[right.block_ids[0]]
        if not all(reliable(by_id[i]) for i in (*left.block_ids, *right.block_ids)):
            continue
        if (
            right_start - left_end in (0, 1)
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
                or block.info.quality_state != "usable"):
            continue
        if not reliable(block):
            continue
        pages = {r.page for r in block.info.regions}
        for offset in (-1, 1):
            adjacent = index + offset
            if not 0 <= adjacent < len(blocks):
                continue
            candidate = blocks[adjacent]
            units = owners.get(candidate.info.block_id, [])
            if not units or not reliable(candidate):
                continue
            if {r.page for r in candidate.info.regions} != pages or len(pages) != 1:
                continue
            unit = units[-1] if offset == -1 else units[0]
            tables.setdefault(unit.unit_id, []).append(block.info.block_id)
    for identifier, references in tables.items():
        links[identifier]["adjacent_table_block_ids_json"] = json.dumps(
            references, ensure_ascii=False
        )
    return links
