"""将真实模型导出重放至正式解析用例，检查来源、质量标记与检索入口。"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import tempfile

import httpx

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    AssetRef, DocumentParseResult, DocumentProcessor, JsonDocumentStore,
)
from knowledge.ingestion.infrastructure.parsing.docling_pdf import DoclingServiceAdapter
from knowledge.ingestion.infrastructure.parsing.tokenization import TokenizerTokenCounter
from knowledge.ingestion.parsing import DocumentParsingService


def _normalized(text: str) -> str:
    return "".join(text.split()).replace("（", "(").replace("）", ")")


async def _parse(input_pdf: Path, directory: Path, payload: dict, tokenizer_path: Path | None) -> dict:
    def respond(request):
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "recorded_conversion"})
        if "/status/" in request.url.path:
            return httpx.Response(200, json={"task_status": "success"})
        return httpx.Response(200, json=payload)

    store = JsonDocumentStore(Path(tempfile.mkdtemp(prefix="integration_", dir=directory)))
    adapter = DoclingServiceAdapter(base_url="http://docling.validation", max_pages_per_task=1000,
                                    transport=httpx.MockTransport(respond))

    class RecordedParser:
        async def parse_document(self, request, *, store):
            document = await adapter.parse_document(request, store=store)
            return DocumentParseResult(document, "auto", warnings=document.warnings)

    counter = TokenizerTokenCounter(str(tokenizer_path), 448) if tokenizer_path else len
    service = DocumentParsingService(pdf_parser=RecordedParser(), other_parser=object(),
                                     document_store=store, processor=DocumentProcessor(count_tokens=counter))
    result = await service.parse(ParseRequest(str(input_pdf), source_root=str(input_pdf.parent),
                                             parser_hint="docling"))
    if not result.chunks:
        raise AssertionError("完整解析未生成检索入口")
    lengths = [counter(chunk.content) for chunk in result.chunks]
    assert max(lengths) <= 448, "检索入口超过计数器预算"
    document = store.load(result.chunks[0].metadata["document_id"])
    document.validate()
    saved = json.loads(store.load_asset(document.raw_parse_asset))
    for segment in saved["segments"]:
        raw = json.loads(store.load_asset(AssetRef(**segment["raw_parse_asset"])))
        assert raw["repair_audit"] == payload["repair_audit"]
    store.resolve_source_pdf(document.source_pdf)
    native_pictures = {p["self_ref"] for p in payload["document"]["json_content"]["pictures"]}
    for decision in payload["repair_audit"]["pictures"]:
        assert decision["selected_child_refs"] and all(ref in native_pictures for ref in decision["selected_child_refs"])
    by_id = {block.info.block_id: block for block in document.blocks}
    for chunk in result.chunks:
        assert chunk.chunk_id and chunk.source_file == document.source_file
        assert chunk.source_pages and all(1 <= page <= document.page_count for page in chunk.source_pages)
        assert all(identifier in by_id for identifier in json.loads(chunk.metadata["block_ids_json"]))
    tables = []
    for block in document.blocks:
        if block.kind in {"table", "figure"} and block.asset is not None:
            store.load_asset(block.asset)
        if block.kind != "table":
            continue
        chunks = [c for c in result.chunks if block.info.block_id in json.loads(c.metadata["block_ids_json"])]
        covered = sorted({row for c in chunks if "row_start" in c.metadata
                          for row in range(c.metadata["row_start"], c.metadata["row_end"])})
        if "table_alignment_repaired" in block.info.issues:
            assert block.info.quality_state == "uncertain"
            assert chunks and all("table_alignment_repaired" in c.metadata["quality_reasons_json"] for c in chunks)
        tables.append({"page": block.info.regions[0].page, "ref": block.info.native_ref,
                       "quality": block.info.quality_state, "reasons": block.info.quality_reasons,
                       "indexed_rows": covered,
                       "cells": [{"text": c.text, "row": c.row_start, "end_row": c.row_end,
                                  "column": c.column_start, "end_column": c.column_end} for c in block.cells]})
    return {"chunks": len(result.chunks), "warnings": result.warnings, "tables": tables,
            "max_chunk_tokens": max(lengths),
            "source_chain_verified": True,
            "evidence_directory": str(store.root),
            "token_counter": str(tokenizer_path) if tokenizer_path else "unicode_characters",
            "http_transport": "recorded_real_conversion"}


def _check_figures(native: dict, cases: list[dict]) -> list[dict]:
    from tests.manual.docling_validation.repairs import _area, _intersection

    results = []
    for case in cases:
        size = native["pages"][str(case["page"])]["size"]
        boxes = []
        for picture in native["pictures"]:
            for provenance in picture["prov"]:
                if provenance["page_no"] != case["page"]:
                    continue
                b = provenance["bbox"]
                top, bottom = b["t"], b["b"]
                if b["coord_origin"] == "BOTTOMLEFT":
                    top, bottom = size["height"] - top, size["height"] - bottom
                boxes.append((b["l"] / size["width"], top / size["height"],
                              b["r"] / size["width"], bottom / size["height"]))
        coverage = [max((_intersection(tuple(region), box) / _area(tuple(region)) for box in boxes), default=0)
                    for region in case["regions"]]
        forbidden = case.get("forbidden")
        candidates = [box for box in boxes if _intersection(tuple(case["regions"][0]), box)
                      / _area(tuple(case["regions"][0])) >= .85]
        contamination = min((_intersection(tuple(forbidden), box) / _area(tuple(forbidden))
                             for box in candidates), default=1) if forbidden else None
        results.append({"case": case["case"], "coverage": coverage,
                        "forbidden_coverage": contamination,
                        "pass": all(value >= .85 for value in coverage)
                        and (contamination is None or contamination < .1)})
    return results


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pdf", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path("tests/fixtures/docling_repairs_cases.json"))
    parser.add_argument("--tokenizer-path", type=Path, help="已有本地分词器目录，使用448 Token预算")
    args = parser.parse_args()
    if args.tokenizer_path is not None:
        args.tokenizer_path = args.tokenizer_path.resolve(strict=True)
        if not args.tokenizer_path.is_dir():
            raise ValueError("分词器路径必须为已有本地目录")
    fixture = json.loads(args.cases.read_text(encoding="utf-8"))
    summaries = {}
    for mode in ("baseline", "both"):
        directory = args.run_dir / mode
        payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
        summary = await _parse(args.input_pdf.resolve(), directory, payload, args.tokenizer_path)
        cells = {(t["page"], c["row"], c["column"]): c for t in summary["tables"] for c in t["cells"]}
        spans = []
        for expected in fixture["spans"]:
            hits = [c for t in summary["tables"] if t["page"] == expected["page"]
                    for c in t["cells"] if _normalized(c["text"]) == _normalized(expected["text"])
                    and c["column"] == expected["column"]]
            spans.append({"expected": expected, "actual": hits,
                          "pass": len(hits) == 1 and [hits[0]["row"], hits[0]["end_row"]] == expected["rows"]})
        numeric = []
        for page, rows in enumerate(fixture["numeric_rows"], 1):
            table = next(t for t in summary["tables"] if t["page"] == page)
            assert table["indexed_rows"] == list(range(1, len(rows) + 1)), "数据行检索入口缺失"
            for row, line in enumerate(rows, 1):
                for column, value in enumerate(line.split(), 5):
                    numeric.append(_normalized(cells.get((page, row, column), {}).get("text", "")) == value)
        native = payload["document"]["json_content"]
        summary.update(spans=spans, span_pass=sum(c["pass"] for c in spans),
                       numeric_pass=sum(numeric), figures=_check_figures(native, fixture["figures"]))
        summary["text_inventory"] = sorted(Counter(
            (tuple(p["page_no"] for p in text["prov"]), text["text"], text["label"])
            for text in native["texts"]
        ).items())
        summaries[mode] = summary
    summaries["text_inventory_equal"] = summaries["baseline"]["text_inventory"] == summaries["both"]["text_inventory"]
    baseline = json.loads((args.run_dir / "baseline" / "payload.json").read_text(encoding="utf-8"))["document"]["json_content"]
    repaired = json.loads((args.run_dir / "both" / "payload.json").read_text(encoding="utf-8"))["document"]["json_content"]
    def inventory(native):
        return Counter((p["page_no"], t["text"]) for t in native["texts"] for p in t["prov"])

    missing = inventory(baseline) - inventory(repaired)
    table_text = {}
    for table in repaired["tables"]:
        for provenance in table["prov"]:
            table_text.setdefault(provenance["page_no"], []).extend(c["text"] for c in table["data"]["table_cells"])
    summaries["removed_duplicate_text"] = [{"page": page, "text": text, "count": count,
                                            "retained_in_table": any(_normalized(text) in _normalized(t)
                                                                     for t in table_text.get(page, []))}
                                           for (page, text), count in missing.items()]
    source_words = ("资料来源", "数据来源", "来源：", "Source")
    def sources(native):
        return Counter((p["page_no"], t["text"]) for t in native["texts"]
                       if any(w in t["text"] for w in source_words) for p in t["prov"])

    summaries["source_text_equal"] = sources(baseline) == sources(repaired)
    for mode in ("baseline", "both"):
        summaries[mode].pop("text_inventory")
    name = "integration_tokenizer.json" if args.tokenizer_path else "integration.json"
    (args.run_dir / name).write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({mode: {key: summaries[mode][key] for key in ("chunks", "span_pass", "numeric_pass", "figures")}
                      for mode in ("baseline", "both")}, ensure_ascii=False, indent=2))
    assert summaries["both"]["numeric_pass"] == 63
    assert summaries["both"]["span_pass"] >= 5
    assert all(case["pass"] for case in summaries["both"]["figures"])
    assert summaries["source_text_equal"]
    assert all(item["retained_in_table"] for item in summaries["removed_duplicate_text"])


if __name__ == "__main__":
    asyncio.run(main())
