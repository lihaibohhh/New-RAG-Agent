"""Docling原生转换协议、重试、预检和临时资产生命周期回归。"""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import JsonDocumentStore
from knowledge.ingestion.infrastructure.parsing.docling_pdf import (
    DoclingParserError, DoclingPreflightAdapter, DoclingServiceAdapter,
)


@pytest.fixture
def source_pdf(tmp_path):
    import fitz

    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        for _ in range(2):
            pdf.new_page(width=600, height=800).insert_text((60, 100), "Native evidence")
        pdf.save(path)
    return path


def native_payload():
    return {"document": {"json_content": {
        "schema_name": "DoclingDocument",
        "pages": {"1": {"size": {"width": 600, "height": 800}}},
        "body": {"children": [{"$ref": "#/texts/0"}]},
        "texts": [{"self_ref": "#/texts/0", "label": "text", "text": "Native evidence",
                   "prov": [{"page_no": 1, "bbox": {
                       "l": 60, "t": 80, "r": 200, "b": 110, "coord_origin": "TOPLEFT",
                   }}]}],
        "tables": [], "pictures": [],
    }}, "status": "success"}


def repaired_payload():
    payload = native_payload()
    native = payload["document"]["json_content"]
    native["body"]["children"].append({"$ref": "#/tables/0"})
    native["tables"] = [{"self_ref": "#/tables/0", "label": "table", "data": {
        "num_rows": 3, "num_cols": 2, "table_cells": [
            {"text": "Category", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
             "start_col_offset_idx": 0, "end_col_offset_idx": 1, "column_header": True},
            {"text": "Value", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
             "start_col_offset_idx": 1, "end_col_offset_idx": 2, "column_header": True},
            {"text": "X", "start_row_offset_idx": 1, "end_row_offset_idx": 3,
             "start_col_offset_idx": 0, "end_col_offset_idx": 1},
            {"text": "1", "start_row_offset_idx": 1, "end_row_offset_idx": 2,
             "start_col_offset_idx": 1, "end_col_offset_idx": 2},
            {"text": "2", "start_row_offset_idx": 2, "end_row_offset_idx": 3,
             "start_col_offset_idx": 1, "end_col_offset_idx": 2},
        ]}, "prov": [{"page_no": 1, "bbox": {
            "l": 60, "t": 140, "r": 300, "b": 240, "coord_origin": "TOPLEFT",
        }}]}]
    payload["repair_audit"] = {"version": 1, "tables": [
        {"table_ref": "#/tables/0", "page": 1, "changes": [{"method": "test_fixture"}]},
    ]}
    return payload


def test_native_picture_rollback_warning_and_audit_are_preserved(source_pdf, tmp_path):
    from knowledge.ingestion.infrastructure.parsing.docling_document import adapt_docling_document

    payload = native_payload()
    payload["repair_audit"] = {
        "version": 1, "tables": [], "pictures": [],
        "picture_strategy": "docling_native_fallback",
        "picture_fallback": {"reason": "picture_child_reference_unresolved", "page": 1,
                             "child_id": 8, "candidate_count": 0},
    }
    native = payload["document"]["json_content"]
    native["body"]["children"].append({"$ref": "#/pictures/0"})
    native["pictures"] = [{"self_ref": "#/pictures/0", "label": "picture", "prov": [
        {"page_no": 1, "bbox": {"l": 60, "t": 180, "r": 300, "b": 400, "coord_origin": "TOPLEFT"}},
    ]}]
    store = JsonDocumentStore(tmp_path / "evidence")
    document = adapt_docling_document(ParseRequest(str(source_pdf)), payload, store=store)
    figure = next(b for b in document.blocks if b.kind == "figure")
    assert figure.info.native_ref == "#/pictures/0" and store.load_asset(figure.asset)
    assert any("docling_picture_split_reverted" in w for w in document.warnings)
    assert json.loads(store.load_asset(document.raw_parse_asset))["repair_audit"] == payload["repair_audit"]


def test_repaired_table_keeps_evidence_and_uncertainty_through_chunks(source_pdf, tmp_path):
    from knowledge.ingestion.document_processing import DocumentProcessor, to_parse_result
    from knowledge.ingestion.infrastructure.parsing.docling_document import adapt_docling_document
    from knowledge.ingestion.quality import apply_quality_decisions, assess_document_quality

    payload = repaired_payload()
    store = JsonDocumentStore(tmp_path / "evidence")
    document = adapt_docling_document(ParseRequest(str(source_pdf)), payload, store=store)
    report = assess_document_quality(document, store)
    assert any(f.code == "table_alignment_repaired" and f.severity == "warning" for f in report.findings)
    decided = apply_quality_decisions(document, report)
    table = next(b for b in decided.blocks if b.kind == "table")
    assert table.info.quality_state == "uncertain" and table.cells[2].row_end == 3
    raw = json.loads(store.load_asset(document.raw_parse_asset))
    assert raw["repair_audit"] == payload["repair_audit"]
    chunks = to_parse_result(DocumentProcessor(count_tokens=len).process(decided)).chunks
    tables = [c for c in chunks if c.doc_type == "table"]
    assert tables and all(c.source_page == 1 for c in tables)
    assert all(c.metadata["quality_state"] == "uncertain" for c in tables)
    assert all("table_alignment_repaired" in c.metadata["quality_reasons_json"] for c in tables)


@pytest.mark.parametrize("invalid", ["version", "reference", "page", "changes"])
def test_invalid_repair_audit_is_rejected(source_pdf, tmp_path, invalid):
    from knowledge.ingestion.document_processing import DocumentValidationError
    from knowledge.ingestion.infrastructure.parsing.docling_document import adapt_docling_document

    payload = repaired_payload()
    audit = payload["repair_audit"]
    if invalid == "version":
        audit["version"] = True
    elif invalid == "reference":
        audit["tables"][0]["table_ref"] = "#/texts/0"
    elif invalid == "page":
        audit["tables"][0]["page"] = True
    else:
        audit["tables"][0]["changes"] = []
    with pytest.raises(DocumentValidationError, match="修复审计"):
        adapt_docling_document(ParseRequest(str(source_pdf)), payload,
                               store=JsonDocumentStore(tmp_path / "evidence"))


@pytest.mark.asyncio
async def test_native_retry_logs_attempts_and_keeps_original_pages(source_pdf, tmp_path, caplog):
    uploads = []
    ready_calls = []

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/v1/convert/file/async"
            uploads.append(request.content.decode("latin1"))
            if len(uploads) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"task_id": "native"})
        if request.url.path == "/ready":
            ready_calls.append(request.url.path)
            return httpx.Response(200)
        if "/status/" in request.url.path:
            return httpx.Response(200, json={"task_status": "success"})
        return httpx.Response(200, json=native_payload())

    adapter = DoclingServiceAdapter(
        base_url="http://docling.test", max_pages_per_task=1, segment_retries=1,
        transport=httpx.MockTransport(handler),
    )
    caplog.set_level(logging.INFO, logger="knowledge.ingestion")
    store = JsonDocumentStore(tmp_path / "evidence")
    result = await adapter.parse_document(ParseRequest(str(source_pdf)), store=store)
    assert len(uploads) == 3 and len(ready_calls) == 1
    assert "segment=1/2 pages=1-1 attempt=2/2" in caplog.text
    assert "原生分段完成 segment=2/2 blocks=1" in caplog.text
    assert [b.info.regions[0].page for b in result.blocks] == [1, 2]
    assert len({b.info.block_id for b in result.blocks}) == 2
    assert all("chunking_max_tokens" not in body for body in uploads)
    assert store.resolve_source_pdf(result.source_pdf).read_bytes() == source_pdf.read_bytes()
    assert len(json.loads(store.load_asset(result.raw_parse_asset))["segments"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_task", "task_failure", "invalid_result", "timeout"])
async def test_native_failure_preserves_source_and_cleans_segments(
    source_pdf, tmp_path, monkeypatch, failure,
):
    paths = []
    original = DoclingServiceAdapter._split_pdf

    def split(*args):
        segments = original(*args)
        paths.extend(s.path for s in segments)
        return segments

    monkeypatch.setattr(DoclingServiceAdapter, "_split_pdf", staticmethod(split))

    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json={} if failure == "missing_task" else {"task_id": "task"})
        if "/status/" in request.url.path:
            status = "failure" if failure == "task_failure" else "pending" if failure == "timeout" else "success"
            return httpx.Response(200, json={"task_status": status})
        return httpx.Response(200, json=[])

    store = JsonDocumentStore(tmp_path / "evidence")
    adapter = DoclingServiceAdapter(
        base_url="http://docling.test", max_pages_per_task=1, segment_retries=0,
        task_timeout=0.001, poll_interval=0.002, transport=httpx.MockTransport(handler),
    )
    with pytest.raises(DoclingParserError):
        await adapter.parse_document(ParseRequest(str(source_pdf)), store=store)
    assert paths and all(not p.exists() for p in paths)
    assert source_pdf.is_file()
    assert store.resolve_source_pdf(store.reference_source_pdf(source_pdf)) == source_pdf
    assert not list((store.root / "assets").glob("*.pdf"))
    assert not list((store.root / "documents").glob("*.json"))


@pytest.mark.parametrize("kwargs", [{"max_pages_per_task": 0}, {"segment_retries": -1}])
def test_native_adapter_rejects_invalid_segmentation_settings(kwargs):
    with pytest.raises(ValueError):
        DoclingServiceAdapter(base_url="http://docling.test", **kwargs)


@pytest.mark.parametrize("enabled,strict,expected_calls", [(False, True, 0), (True, False, 0), (True, True, 1)])
def test_preflight_setting_only_controls_service_readiness(enabled, strict, expected_calls):
    class Client:
        calls = 0

        async def ensure_ready(self):
            self.calls += 1
            raise DoclingParserError("offline failure")

    client = Client()
    preflight = DoclingPreflightAdapter(client=client, enabled=enabled, strict_mode=strict)
    if expected_calls:
        with pytest.raises(RuntimeError, match="预检失败"):
            preflight.ensure_ready()
    else:
        preflight.ensure_ready()
    assert client.calls == expected_calls
