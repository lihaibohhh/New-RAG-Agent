"""Docling 建库转换使用的保守跨行匹配、列校正和图片候选规则。"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
from statistics import median


def _box(value: object) -> tuple[float, float, float, float]:
    if isinstance(value, dict):
        if value.get("coord_origin", "TOPLEFT") != "TOPLEFT":
            raise ValueError("候选框必须使用 TOPLEFT 坐标")
        value = [value[key] for key in ("l", "t", "r", "b")]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("候选框必须包含四个坐标")
    result = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in result):
        raise ValueError("候选框坐标必须有限")
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError("候选框面积必须为正")
    return result


def _area(box: tuple) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a: tuple, b: tuple) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def restore_spanning_matches(details: dict) -> tuple[dict, list[dict]]:
    """只补充唯一、未占用的跨行候选，保留输入和原始跨度。"""
    result = deepcopy(details)
    cells = result["table_cells"]
    matches = result["matches"]
    tokens = result["pdf_cells"]
    by_id = {cell["cell_id"]: cell for cell in cells}
    claimed = {m["table_cell_id"] for values in matches.values() for m in values}
    anchors: dict[int, list[float]] = defaultdict(list)
    for token in tokens:
        links = matches.get(str(token["id"]), matches.get(token["id"], []))
        if len(links) != 1:
            continue
        cell = by_id[links[0]["table_cell_id"]]
        if cell.get("rowspan_val", 1) != 1 or cell.get("colspan_val", 1) != 1:
            continue
        box = _box(token["bbox"])
        anchors[cell["row_id"]].append((box[1] + box[3]) / 2)
    centers = {row: median(values) for row, values in anchors.items()}
    rows = sorted(centers)
    gaps = [centers[b] - centers[a] for a, b in zip(rows, rows[1:]) if b == a + 1]
    if len(gaps) < 2 or min(gaps) <= 0:
        return result, []
    step = median(gaps)
    proposals = []
    for token in tokens:
        if not token["text"].strip() or matches.get(
            str(token["id"]), matches.get(token["id"])
        ):
            continue
        box = _box(token["bbox"])
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        candidates = []
        for cell in cells:
            span, start = cell.get("rowspan_val", 1), cell["row_id"]
            if span < 2 or span > len(centers) or cell["cell_id"] in claimed:
                continue
            covered = list(range(start, start + span))
            if not all(row in centers for row in covered):
                continue
            distances = [centers[b] - centers[a] for a, b in zip(covered, covered[1:])]
            if not distances or min(distances) <= 0 or max(distances) > 2 * step:
                continue
            predicted = _box(cell["bbox"])
            envelope = [
                predicted[0],
                centers[start] - step / 2,
                predicted[2],
                centers[start + span - 1] + step / 2,
            ]
            if (
                predicted[0] <= x <= predicted[2]
                and envelope[1] <= y <= envelope[3]
                and _intersection(tuple(envelope), box) / _area(box) >= 0.8
            ):
                candidates.append((cell, envelope))
        if len(candidates) == 1:
            proposals.append((token, *candidates[0]))
    counts = Counter(cell["cell_id"] for _, cell, _ in proposals)
    audit = []
    for token, cell, envelope in proposals:
        if counts[cell["cell_id"]] != 1:
            continue
        original = deepcopy(cell)
        cell["bbox"] = envelope
        token_box = _box(token["bbox"])
        overlap = _intersection(tuple(envelope), token_box) / _area(token_box)
        matches[str(token["id"])] = [
            {"table_cell_id": cell["cell_id"], "iopdf": overlap}
        ]
        audit.append(
            {
                "token_id": token["id"],
                "text": token["text"],
                "original_cell": original,
                "aligned_cell": deepcopy(cell),
                "anchor_rows": list(
                    range(cell["row_id"], cell["row_id"] + cell["rowspan_val"])
                ),
                "method": "unique_unmatched_spanning_cell",
            }
        )
    return result, audit


def realign_column_cycles(native: dict) -> list[dict]:
    """仅修复多行一致的列编号置换，原文字和几何坐标均不改写。"""
    records = []
    for table in native.get("tables", []):
        data = table.get("data", {})
        count = data.get("num_cols", 0)
        cells = data.get("table_cells", [])
        if not isinstance(count, int) or count < 3 or len(table.get("prov", [])) != 1:
            continue
        headers = defaultdict(list)
        for cell in cells:
            if (
                cell.get("column_header")
                and cell.get("end_col_offset_idx", 0)
                - cell.get("start_col_offset_idx", 0)
                == 1
                and cell.get("bbox")
            ):
                box = cell["bbox"]
                headers[cell["start_col_offset_idx"]].append((box["l"] + box["r"]) / 2)
        if set(headers) != set(range(count)):
            continue
        anchors = [median(headers[i]) for i in range(count)]
        gaps = [b - a for a, b in zip(anchors, anchors[1:])]
        if min(gaps) <= 0:
            continue
        provenance = table["prov"][0]
        table_box = provenance["bbox"]
        bounds = [
            table_box["l"],
            *((a + b) / 2 for a, b in zip(anchors, anchors[1:])),
            table_box["r"],
        ]
        rows = defaultdict(list)
        for index, cell in enumerate(cells):
            if not cell.get("column_header"):
                rows[cell["start_row_offset_idx"]].append((index, cell))
        proposals = []
        for row, entries in rows.items():
            if len(entries) != count or {
                c["start_col_offset_idx"] for _, c in entries
            } != set(range(count)):
                continue
            permutation, mapped = {}, []
            for index, cell in entries:
                if (
                    cell["end_row_offset_idx"] - row != 1
                    or cell["end_col_offset_idx"] - cell["start_col_offset_idx"] != 1
                    or not cell.get("bbox")
                    or not cell.get("text", "").strip()
                ):
                    break
                box = cell["bbox"]
                center = (box["l"] + box["r"]) / 2
                column = min(range(count), key=lambda i: abs(center - anchors[i]))
                if abs(center - anchors[column]) > 0.4 * min(gaps) or box["r"] - box[
                    "l"
                ] > 1.4 * (bounds[column + 1] - bounds[column]):
                    break
                permutation[cell["start_col_offset_idx"]] = column
                mapped.append((index, column))
            else:
                if set(permutation.values()) == set(range(count)):
                    proposals.append(
                        (row, tuple(permutation[i] for i in range(count)), mapped)
                    )
        frequencies = Counter(p[1] for p in proposals)
        if not frequencies:
            continue
        permutation, support = frequencies.most_common(1)[0]
        if (
            permutation == tuple(range(count))
            or support < 2
            or support < 0.8 * len(proposals)
        ):
            continue
        changes = []
        for row, proposed, mapped in proposals:
            if proposed != permutation:
                continue
            for index, column in mapped:
                cell = cells[index]
                if cell["start_col_offset_idx"] == column:
                    continue
                original = deepcopy(cell)
                cell.update(start_col_offset_idx=column, end_col_offset_idx=column + 1)
                changes.append(
                    {
                        "method": "header_anchored_column_cycle",
                        "row": row,
                        "original_cell": original,
                        "aligned_cell": deepcopy(cell),
                    }
                )
        if changes:
            box = table_box
            height = native["pages"][str(provenance["page_no"])]["size"]["height"]
            coords = [box["l"], height - box["t"], box["r"], height - box["b"]]
            if box.get("coord_origin") == "TOPLEFT":
                coords = [box[k] for k in ("l", "t", "r", "b")]
            records.append(
                {
                    "table_ref": table["self_ref"],
                    "page": provenance["page_no"],
                    "bbox": coords,
                    "changes": changes,
                    "header_centers": anchors,
                    "column_permutation": permutation,
                    "supporting_rows": support,
                }
            )
    return records


def picture_parent_decisions(pictures: list[dict], tables: list[dict]) -> list[dict]:
    """仅移除有独立子图或表格冲突证据的父候选，保留父级审计。"""
    boxes = {p["id"]: _box(p["bbox"]) for p in pictures}
    table_boxes = [_box(t["bbox"]) for t in tables]
    decisions = []
    for parent in pictures:
        outer = boxes[parent["id"]]
        children = [
            p
            for p in pictures
            if p["id"] != parent["id"]
            and _area(boxes[p["id"]]) < 0.75 * _area(outer)
            and _intersection(outer, boxes[p["id"]]) / _area(boxes[p["id"]]) >= 0.95
            and p["confidence"] - parent["confidence"] >= 0.05
        ]
        # 只保留这一层的最大子候选，避免将同一子图重复计数。
        children = [
            p
            for p in children
            if not any(
                p["id"] != other["id"]
                and _area(boxes[p["id"]]) < _area(boxes[other["id"]])
                and _intersection(boxes[p["id"]], boxes[other["id"]])
                / _area(boxes[p["id"]])
                >= 0.95
                for other in children
            )
        ]
        independent = len(children) >= 2 and all(
            _intersection(boxes[a["id"]], boxes[b["id"]])
            / min(_area(boxes[a["id"]]), _area(boxes[b["id"]]))
            < 0.1
            for i, a in enumerate(children)
            for b in children[i + 1 :]
        )
        coverage = sum(_area(boxes[p["id"]]) for p in children) / _area(outer)
        separate_table = bool(children) and any(
            _intersection(outer, table) / _area(table) >= 0.8
            and all(
                _intersection(boxes[p["id"]], table) / _area(table) < 0.1
                for p in children
            )
            for table in table_boxes
        )
        if (independent and coverage >= 0.5) or separate_table:
            decisions.append(
                {
                    "parent": deepcopy(parent),
                    "child_ids": [p["id"] for p in children],
                    "children": deepcopy(children),
                    "reason": "independent_subfigures"
                    if independent and coverage >= 0.5
                    else "separate_table_inside_parent",
                }
            )
    return decisions
