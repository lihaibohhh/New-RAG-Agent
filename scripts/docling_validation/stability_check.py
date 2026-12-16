"""以预先人工标注的区域选择表格/图像，分别检查结构与检索曝光。"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import unicodedata

from knowledge.ingestion.document_processing import (
    FigureBlock,
    JsonDocumentStore,
    TableBlock,
)
from knowledge.ingestion.document_processing.figure_context import figure_context_text


def normalized(value: str) -> str:
    return (
        re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))
        .replace(",", "")
        .replace("−", "-")
        .replace("～", "~")
        .lower()
    )


def equal(actual: str, expected: str, *, contains: bool = False) -> bool:
    a, b = normalized(actual), normalized(expected)
    if contains:
        return b in a
    if a == b:
        return True
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False


def overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def choose(blocks, case, kinds):
    candidates = []
    target = case["region"]
    for block in blocks:
        if not isinstance(block, kinds):
            continue
        for region in block.info.regions:
            if region.page != case["page"] or region.bbox is None:
                continue
            box = region.bbox
            intersection = overlap(box, target)
            union = (
                (box[2] - box[0]) * (box[3] - box[1])
                + (target[2] - target[0]) * (target[3] - target[1])
                - intersection
            )
            if intersection > 0:
                candidates.append((intersection / union, block))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1] if candidates and candidates[0][0] >= 0.15 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = {"tables": [], "figures": []}
    documents, units = {}, {}
    base = args.root / "runs" / args.label if args.label else args.root
    for sample_dir in base.iterdir():
        path = sample_dir / "evidence" / "documents"
        if not path.is_dir() or not (sample_dir / "chunks.json").is_file():
            continue
        data = json.loads(next(path.glob("*.json")).read_text(encoding="utf-8"))
        documents[sample_dir.name] = JsonDocumentStore(sample_dir / "evidence").load(
            data["document_id"]
        )
        units[sample_dir.name] = json.loads(
            (sample_dir / "chunks.json").read_text(encoding="utf-8")
        )
    fixtures = Path(__file__).parents[2] / "tests" / "fixtures"
    for kind in ("tables", "figures"):
        for case in json.loads(
            (fixtures / f"pdf_stability_{kind}.json").read_text(encoding="utf-8")
        )["cases"]:
            document = documents.get(case["sample"])
            block = (
                choose(
                    document.blocks,
                    case,
                    (TableBlock,)
                    if kind == "tables"
                    else (
                        (FigureBlock, TableBlock)
                        if case.get("allow_table")
                        else (FigureBlock,)
                    ),
                )
                if document
                else None
            )
            record = {
                "id": case["id"],
                "sample": case["sample"],
                "page": case["page"],
                "found": block is not None,
                "block_id": block.info.block_id if block else None,
            }
            if kind == "tables" and block is None:
                record.update(
                    cells=[
                        {
                            "row": r,
                            "column": c,
                            "expected": v,
                            "actual": [],
                            "pass": False,
                        }
                        for r, c, v in case["cells"]
                    ],
                    all_cells_pass=False,
                )
            if block is not None:
                record["quality"] = block.info.quality_state
                indexed = [
                    u
                    for u in units[case["sample"]]
                    if block.info.block_id
                    in json.loads(u["metadata"]["block_ids_json"])
                ]
                record["indexed"] = bool(indexed)
                if kind == "tables":
                    checks = []
                    for row, col, value in case["cells"]:
                        matches = [
                            cell.text
                            for cell in block.cells
                            if cell.row_start <= row < cell.row_end
                            and cell.column_start <= col < cell.column_end
                        ]
                        checks.append(
                            {
                                "row": row,
                                "column": col,
                                "expected": value,
                                "actual": matches,
                                "pass": len(matches) == 1
                                and equal(
                                    matches[0],
                                    value,
                                    contains=case.get("text_match") == "contains",
                                ),
                            }
                        )
                    record.update(
                        cells=checks,
                        all_cells_pass=all(c["pass"] for c in checks),
                        rows=block.row_count,
                        columns=block.column_count,
                    )
                else:
                    text = (
                        figure_context_text(
                            block, {b.info.block_id: b for b in document.blocks}
                        )
                        if isinstance(block, FigureBlock)
                        else ""
                    )
                    if isinstance(block, FigureBlock):
                        text += "\n" + "\n".join(span.text for span in block.ocr_spans)
                        record["view"] = (
                            block.context_view.asset.storage_key
                            if block.context_view
                            else None
                        )
                    else:
                        text += "\n".join(c.text for c in block.cells)
                    record.update(
                        title_pass=normalized(case["title"]) in normalized(text),
                        unit_checks={
                            unit: normalized(unit) in normalized(text)
                            for unit in case["units"]
                        },
                        context_text=text,
                    )
            results[kind].append(record)
    results["counts"] = {
        "table_targets": len(results["tables"]),
        "table_found": sum(r["found"] for r in results["tables"]),
        "table_cells_pass": sum(
            c["pass"] for r in results["tables"] for c in r.get("cells", [])
        ),
        "table_cells_total": sum(len(c["cells"]) for c in results["tables"]),
        "figure_found": sum(r["found"] for r in results["figures"]),
        "figure_title_pass": sum(
            r.get("title_pass", False) for r in results["figures"]
        ),
    }
    output = args.output or base / "checks.json"
    if output.exists():
        raise ValueError("检查输出已存在，另选--output以保留历史证据")
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
