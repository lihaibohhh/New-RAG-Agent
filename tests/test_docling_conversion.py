"""建库 Docling 转换的离线 HTTP、任务和资源边界回归。"""

import asyncio
import json
from pathlib import Path

from asgi_lifespan import LifespanManager
import httpx
import pytest
import yaml

from knowledge.server import create_docling_app as create_app
from knowledge.ingestion.infrastructure.parsing.docling_pdf import DoclingServiceAdapter
from knowledge.settings import DoclingConversionSettings


def test_default_deployment_runs_the_ingestion_conversion_factory():
    compose = yaml.safe_load((Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text(encoding="utf-8"))
    docling = compose["services"]["docling"]
    assert "knowledge.server:create_docling_app" in docling["command"]
    assert "--factory" in docling["command"]
    assert "5001" in docling["command"]
    assert "./knowledge:/workspace/knowledge:ro" in docling["volumes"]
    assert "DOCLING_BASE_URL=http://docling:5001" in compose["services"]["knowledge-service"]["environment"]


def test_conversion_compile_setting_defaults_off_and_validates_environment():
    assert not DoclingConversionSettings.from_env({}).compile_torch_models
    configured = DoclingConversionSettings.from_env({
        "DOCLING_API_KEY": "fake-secret",
        "DOCLING_INFERENCE_COMPILE_TORCH_MODELS": "true",
    })
    assert configured.compile_torch_models and configured.api_key == "fake-secret"
    with pytest.raises(ValueError, match="DOCLING_INFERENCE_COMPILE_TORCH_MODELS"):
        DoclingConversionSettings.from_env({"DOCLING_INFERENCE_COMPILE_TORCH_MODELS": "invalid"})


@pytest.mark.asyncio
@pytest.mark.parametrize("compile_models", [False, True])
async def test_conversion_passes_compile_policy_to_isolated_worker(
    tmp_path, monkeypatch, compile_models,
):
    from knowledge.ingestion import conversion

    launched = {}

    class Process:
        returncode = 0

        async def wait(self):
            return 0

    async def launch(*args, **kwargs):
        launched.update(args=args, **kwargs)
        return Process()

    monkeypatch.setenv("DOCLING_INFERENCE_COMPILE_TORCH_MODELS", str(not compile_models).lower())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    service = conversion.DoclingConversion(
        DoclingConversionSettings(compile_torch_models=compile_models),
    )
    await service._execute(tmp_path / "input.pdf", tmp_path / "result.json", True, False, 1800, "both")
    assert launched["env"]["DOCLING_INFERENCE_COMPILE_TORCH_MODELS"] == str(compile_models).lower()
    args = launched["args"]
    assert args[args.index("--ocr") + 1] == "true"
    assert args[args.index("--mode") + 1] == "both"
    assert args[args.index("--force-ocr") + 1] == "false"


@pytest.mark.asyncio
async def test_conversion_http_to_formal_pipeline_preserves_repairs_and_source(tmp_path):
    import fitz

    from knowledge.ingestion.contracts import ParseRequest
    from knowledge.ingestion.document_processing import (
        DocumentProcessor, JsonDocumentStore,
    )
    from knowledge.ingestion.infrastructure.parsing.local_pdf import LocalPdfParserAdapter
    from knowledge.ingestion.parsing import DocumentParsingService
    from knowledge.ingestion.pdf_routing import PdfParserRouter

    source = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        pdf.new_page(width=600, height=800).insert_text((60, 70), "Source for repaired table")
        pdf.save(source)

    async def repaired_runner(source, output, ocr, force, timeout, mode):
        assert mode == "both"
        payload = {"status": "success", "document": {"json_content": {
            "texts": [], "pictures": [], "pages": {"1": {"size": {"width": 600, "height": 800}}},
            "body": {"children": [{"$ref": "#/tables/0"}]},
            "tables": [{"self_ref": "#/tables/0", "label": "table", "data": {
                "num_rows": 2, "num_cols": 1, "table_cells": [
                    {"text": "Unit: minutes/year", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
                     "start_col_offset_idx": 0, "end_col_offset_idx": 1, "column_header": True},
                    {"text": "662.6", "start_row_offset_idx": 1, "end_row_offset_idx": 2,
                     "start_col_offset_idx": 0, "end_col_offset_idx": 1},
                ]}, "prov": [{"page_no": 1, "bbox": {
                    "l": 60, "t": 100, "r": 300, "b": 200, "coord_origin": "TOPLEFT",
                }}]}],
        }}, "repair_audit": {"version": 1, "pictures": [], "tables": [{
            "table_ref": "#/tables/0", "page": 1, "changes": [{"method": "offline_fixture"}],
        }]}}
        output.write_text(json.dumps(payload), encoding="utf-8")

    app = create_app(runner=repaired_runner)
    async with LifespanManager(app):
        adapter = DoclingServiceAdapter(base_url="http://test", poll_interval=.01,
                                       transport=httpx.ASGITransport(app=app))
        store = JsonDocumentStore(tmp_path / "evidence")
        parser = DocumentParsingService(
            pdf_parser=PdfParserRouter(local_parser=LocalPdfParserAdapter(),
                                       docling_parser=adapter, docling_enabled=True, mode="docling"),
            other_parser=None, document_store=store, processor=DocumentProcessor(count_tokens=len),
        )
        result = await parser.parse(ParseRequest(str(source)))
    assert result.chunks
    assert any("662.6" in c.content and "minutes/year" in c.content for c in result.chunks)
    assert all(c.source_file == "report.pdf" and c.source_page == 1 for c in result.chunks)
    assert all(c.metadata["quality_state"] == "uncertain" for c in result.chunks)
    assert all("table_alignment_repaired" in c.metadata["quality_reasons_json"] for c in result.chunks)
    saved = store.load(result.chunks[0].metadata["document_id"])
    assert store.resolve_source_pdf(saved.source_pdf) == source
    assert next(b for b in saved.blocks if b.kind == "table").cells[1].text == "662.6"


async def good_runner(source, output, ocr, force, timeout, mode):
    assert source.read_bytes().startswith(b"%PDF-")
    output.write_text(json.dumps({"status": "success", "document": {"json_content": {
        "texts": [], "tables": [], "pictures": [],
    }}, "repair_audit": {"version": 1, "mode": mode, "tables": [], "pictures": []}}), encoding="utf-8")


async def wait_result(client, task_id):
    for _ in range(100):
        result = await client.get(f"/v1/status/poll/{task_id}")
        if result.json()["task_status"] not in {"pending", "running"}:
            return result.json()
        await asyncio.sleep(.01)
    raise AssertionError("fake worker did not finish")


@pytest.mark.asyncio
async def test_existing_adapter_protocol_and_authentication(tmp_path):
    app = create_app(DoclingConversionSettings(api_key="fake-secret"), runner=good_runner)
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        adapter = DoclingServiceAdapter(base_url="http://test", api_key="fake-secret", transport=transport, poll_interval=.01)
        await adapter.ensure_ready()
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as denied:
            assert (await denied.get("/ready")).status_code == 401
            assert (await denied.post("/v1/convert/file/async", files={"files": ("input.pdf", b"%PDF-test")})).status_code == 401
        async with httpx.AsyncClient(transport=transport, base_url="http://test", headers={"X-Api-Key": "fake-secret"}) as client:
            path = tmp_path / "input.pdf"
            path.write_bytes(b"%PDF-test")
            from knowledge.ingestion.contracts import ParseRequest
            result = await adapter._submit_native_and_collect(client, path, ParseRequest(str(path)))
            assert result["repair_audit"]["mode"] == "both"
            assert result["status"] == "success"
            assert (await client.get("/v1/result/unknown")).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["type", "signature", "size", "mode", "force", "timeout"])
async def test_rejects_invalid_uploads_and_unsupported_options(option):
    app = create_app(DoclingConversionSettings(max_upload_bytes=20), runner=good_runner)
    filename, content, data = "input.pdf", b"%PDF-test", {}
    if option == "type":
        filename = "input.txt"
    elif option == "signature":
        content = b"not PDF"
    elif option == "size":
        content += b"x" * 30
    elif option == "mode":
        data["table_mode"] = "accurate"
    elif option == "force":
        data.update(do_ocr="false", force_ocr="true")
    else:
        data["document_timeout"] = "3601"
    async with LifespanManager(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/convert/file/async", files={"files": (filename, content)}, data=data)
        assert response.status_code == (413 if option == "size" else 422)
        assert not list(app.state.work_root.iterdir())


@pytest.mark.asyncio
async def test_capacity_reservation_and_shutdown_cancels_worker():
    cancelled = asyncio.Event()
    async def blocked(*args):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    app = create_app(DoclingConversionSettings(max_tasks=1), runner=blocked)
    async with LifespanManager(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        responses = await asyncio.gather(*(client.post("/v1/convert/file/async", files={"files": ("input.pdf", b"%PDF-test")}) for _ in range(2)))
        assert sorted(response.status_code for response in responses) == [200, 503]
        identifier = next(r.json()["task_id"] for r in responses if r.status_code == 200)
        assert (await client.get(f"/v1/result/{identifier}")).status_code == 409
        await asyncio.sleep(.01)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_failed_worker_never_becomes_success_or_leaks_exception():
    async def failed(*args):
        raise RuntimeError("private-provider-data")
    app = create_app(runner=failed)
    async with LifespanManager(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/convert/file/async", files={"files": ("input.pdf", b"%PDF-test")})
        state = await wait_result(client, response.json()["task_id"])
        assert state["task_status"] == "failure" and state["error_message"] == "RuntimeError"
        assert "private-provider-data" not in json.dumps(state)
        assert (await client.get(f"/v1/result/{state['task_id']}")).status_code == 409


@pytest.mark.asyncio
async def test_timeout_cancels_job_and_releases_capacity():
    cancelled = asyncio.Event()
    async def blocked(*args):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    app = create_app(DoclingConversionSettings(max_tasks=1), runner=blocked)
    async with LifespanManager(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/convert/file/async", files={"files": ("input.pdf", b"%PDF-test")}, data={"document_timeout": "1"})
        await asyncio.sleep(1.05)
        state = await wait_result(client, response.json()["task_id"])
        assert state["error_message"] == "TimeoutError" and cancelled.is_set()
        assert (await client.post("/v1/convert/file/async", files={"files": ("input.pdf", b"%PDF-test")})).status_code == 200
