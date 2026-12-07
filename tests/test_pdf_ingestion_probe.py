from __future__ import annotations

import httpx
import pytest

from experiments.pdf_ingestion.probe import (
    CapturingDoclingAdapter,
    create_run_dir,
    parse_pages,
    text_metrics,
    write_json,
)
from knowledge.ingestion.contracts import ParseRequest


class Tokenizer:
    model_max_length = 20

    def encode(self, text, add_special_tokens=True):
        return list(text) + ([0, 0] if add_special_tokens else [])


@pytest.mark.parametrize("value", ["0", "4-2", "", "1,", "x", "1-100001"])
def test_invalid_pages(value):
    with pytest.raises(ValueError):
        parse_pages(value)


def test_pages_and_tail_visibility():
    assert parse_pages("4,2-4") == (2, 3, 4)
    metrics = text_metrics("header\nheader\n" + "a" * 30 + "尾行", Tokenizer(), ["尾行"], 20)
    assert metrics["exceeds_model_limit"] is True
    assert metrics["terms"]["尾行"]["count"] == 1
    assert metrics["terms"]["尾行"]["in_response_prefix"] is False
    assert metrics["repeated_lines"] == [{"text": "header", "count": 2}]


def test_output_rejects_source_and_existing_directory(tmp_path):
    pdf = tmp_path / "input" / "report.pdf"
    pdf.parent.mkdir()
    with pytest.raises(ValueError):
        create_run_dir(str(pdf.parent / "run"), pdf)
    target = create_run_dir(str(tmp_path / "run"), pdf)
    with pytest.raises(FileExistsError):
        create_run_dir(str(target), pdf)
    write_json(target / "payload.json", {"text": "fake-secret"}, "fake-secret")
    assert "fake-secret" not in (target / "payload.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_json(target / "payload.json", {})


@pytest.mark.asyncio
async def test_legacy_docling_probe_is_retired_before_network(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        raise AssertionError("退役入口不得访问网络")

    adapter = CapturingDoclingAdapter(
        run_dir=tmp_path, pages=(4,), table_mode="accurate", base_url="http://docling.test",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match="已退役"):
        await adapter.parse(ParseRequest("report.pdf"))
    assert calls == []


def test_legacy_local_probe_requires_frozen_baseline():
    from experiments.pdf_ingestion.probe import local_probe

    with pytest.raises(RuntimeError, match="冻结结果"):
        local_probe()

def test_report_preserves_raw_and_ingestion_stages(tmp_path):
    import argparse
    import json
    from experiments.pdf_ingestion.probe import save_results, write_report
    from knowledge.ingestion.contracts import ParsedChunk, ParseResult

    chunk = ParsedChunk(content="Issuer | 1.25", source_file="report.pdf", source_page=4,
                        source_pages=(4,), chunk_id="table", doc_type="table",
                        metadata={"doc_items": ["#/tables/0"]})
    result = ParseResult(source_file="report.pdf", parser_name="local", chunks=(chunk,))
    args = argparse.Namespace(expect=["1.25"], max_chars=5)
    write_json(tmp_path / "local_tables.json", [{"source_page": 4, "table_index": 0,
                                                "row_widths": [2], "cells": [["Issuer", "1.25"]]}])
    summary = {"local": save_results("local", result, tmp_path / "report.pdf", (4,),
                                    tmp_path, Tokenizer(), args)}
    write_report(tmp_path, summary, (4,))
    assert summary["local"]["terms"]["1.25"] == ["table"]
    assert "1.25" in (tmp_path / "report.md").read_text(encoding="utf-8")
    normalized = json.loads((tmp_path / "local_normalized.json").read_text(encoding="utf-8"))
    documents = json.loads((tmp_path / "local_documents.json").read_text(encoding="utf-8"))
    assert normalized["chunks"][0]["metadata"]["doc_items"] == ["#/tables/0"]
    assert "doc_items" not in documents[0]["metadata"]
