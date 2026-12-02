from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pytest

from knowledge.contracts import KnowledgeDocument
from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.infrastructure.parsing.docling_pdf import DoclingServiceAdapter, _PdfSegment
from knowledge.ingestion.service import IngestionPipeline
from knowledge.settings import IngestionBatchSettings


@pytest.mark.parametrize("fail_fast", [False, True])
def test_progress_counts_failures_and_empty_documents_without_claiming_early_completion(
    tmp_path, monkeypatch, caplog, fail_fast,
):
    import knowledge.ingestion.service as service

    class Writer:
        def write(self, documents, **kwargs):
            assert "建库批次开始" in caplog.text
            assert "建库流程结束" not in caplog.text

    class Manifest:
        def save(self, record):
            pass

    def parse(args):
        path, fingerprint, *_ = args
        if Path(path).stem == "empty":
            return path, fingerprint, [], None, 0.1
        if Path(path).stem == "bad":
            return path, fingerprint, [], "synthetic failure", 0.2
        return path, fingerprint, [KnowledgeDocument("正文")], None, 0.3

    monkeypatch.setattr(service, "_parse_one", parse)
    caplog.set_level(logging.INFO, logger="knowledge.ingestion")
    pipeline = IngestionPipeline(
        writer=Writer(), manifest=Manifest(), preflight=object(), document_parser=object(),
        index_changed=object(), config=IngestionBatchSettings(workers=1, batch_size=1, fail_fast=fail_fast),
    )
    files = [tmp_path / f"{name}.txt" for name in ("good", "empty", "bad")]
    kwargs = dict(data_path=tmp_path, data_dir=str(tmp_path), all_files=files,
                  new_files=[(p, "hash") for p in files], skipped_files=[], hash_record={})
    if fail_fast:
        with pytest.raises(RuntimeError, match="严格建库"):
            pipeline._run_pipeline(**kwargs)
        assert "建库中止 processed=3/3 succeeded=1 failed=1 empty=1 written_chunks=1" in caplog.text
        assert "建库流程结束" not in caplog.text
    else:
        pipeline._run_pipeline(**kwargs)
        assert "建库流程结束 processed=3/3 succeeded=1 failed=1 empty=1 written_chunks=1" in caplog.text
        assert caplog.text.index("建库批次完成") < caplog.text.index("建库流程结束")
    assert "解析进度 2/3 status=empty" in caplog.text
    assert "解析进度 3/3 status=failed" in caplog.text


@pytest.mark.asyncio
async def test_docling_logs_segment_attempt_and_completion_after_retry(monkeypatch, caplog, tmp_path):
    adapter = DoclingServiceAdapter(base_url="http://fake", segment_retries=1)
    calls = 0

    async def submit(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("synthetic failure")
        return {"chunks": [{"chunk_index": 0, "text": "正文", "page_numbers": [1]}]}

    async def ready(*args):
        pass

    monkeypatch.setattr(adapter, "_submit_and_collect", submit)
    monkeypatch.setattr(adapter, "_wait_until_ready", ready)
    caplog.set_level(logging.INFO, logger="knowledge.ingestion")
    segment = _PdfSegment(tmp_path / "segment.pdf", 2, 4, 6)
    result = await adapter._parse_segment_with_retries(
        None, request=ParseRequest(file_path="report.pdf"), upload_path=segment.path,
        do_ocr=False, force_ocr=False, segment=segment, segment_count=3,
    )
    assert result.chunks[0].source_page == 4
    assert "segment=2/3 pages=4-6 attempt=1/2" in caplog.text
    assert "segment=2/3 pages=4-6 attempt=2/2" in caplog.text
    assert caplog.text.count("分段完成") == 1


def test_scan_logs_no_pending_work_without_initializing_resources(tmp_path, caplog):
    class Manifest:
        def load(self):
            return {}

    class Unused:
        def __getattr__(self, name):
            raise AssertionError(f"empty corpus must not initialize {name}")

    caplog.set_level(logging.INFO, logger="knowledge.ingestion")
    pipeline = IngestionPipeline(writer=Unused(), manifest=Manifest(), preflight=Unused(),
                                 document_parser=Unused(), index_changed=Unused())
    # 无支持文件时也要明确告知扫描结束，而非日志停在“开始扫描”。
    result = pipeline._build_sync(str(tmp_path))
    assert result["status"] == "no_supported_files"
    assert "数据目录没有支持的文件" in caplog.text
