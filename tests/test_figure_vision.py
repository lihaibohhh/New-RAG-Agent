"""图片语义增强的离线契约、失败边界和正式解析链路验证。"""

from dataclasses import replace
import json

import httpx
import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentParseResult, DocumentProcessor, FigureBlock, JsonDocumentStore,
    OcrSpan, ParsedDocument, RelatedContext, SourceRegion, TextBlock, to_parse_result,
)
from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
from knowledge.ingestion.parsing import DocumentParsingService
from knowledge.settings import FigureVisionSettings, KnowledgeSettings


def sample(tmp_path, count=1):
    import fitz

    store = JsonDocumentStore(tmp_path / "evidence")
    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 80), "Offline report")
        image = page.get_pixmap().tobytes("png")
        pdf.save(path)
    asset = store.save_asset(image, media_type="image/png")
    raw = store.save_asset(b'{}', media_type="application/json")
    title = TextBlock(BlockInfo("title", "report", (SourceRegion(1),), role="caption"), "行业趋势")
    figures = tuple(FigureBlock(
        BlockInfo(f"figure{i}", "report", (SourceRegion(1),), role="body"),
        asset, (OcrSpan("原始OCR"),), RelatedContext(title_ids=("title",)),
    ) for i in range(count))
    doc = ParsedDocument("report", "report.pdf", "fake", (title, *figures), page_count=1,
                         source_pdf=store.reference_source_pdf(path), raw_parse_asset=raw)
    return path, store, doc


def reply(*, kind="chart", summary="新能源占比逐年上升", finish="stop"):
    return {"model": "fake-vision-version", "choices": [{"finish_reason": finish, "message": {
        "content": json.dumps({"kind": kind, "summary": summary, "uncertainties": ["缺少单位"]})}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 30}}


def enricher(handler, **kwargs):
    kwargs.setdefault("schema_retries", 0)
    return FigureVisionEnricher(FigureVisionSettings(
        enabled=True, base_url="https://vision.test/v1", model="fake-vision", api_key="fake-secret", **kwargs,
    ), transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_picture_evidence_roundtrip_and_generated_labels_survive_chunk_split(tmp_path):
    _, store, doc = sample(tmp_path)
    calls = []

    def handler(request):
        calls.append(request)
        body = json.loads(request.content)
        assert str(request.url) == "https://vision.test/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-secret"
        assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert "行业趋势" in body["messages"][1]["content"][0]["text"]
        return httpx.Response(200, json=reply(summary="新能源占比逐年上升；" * 30))

    adapter = enricher(handler)
    enhanced = await adapter.enrich(doc, store)
    assert enhanced.blocks[1].ocr_spans == doc.blocks[1].ocr_spans
    assert enhanced.blocks[1].asset == doc.blocks[1].asset
    assert enhanced.blocks[1].vision.input_asset_id == doc.blocks[1].asset.asset_id
    evidence = store.load_asset(enhanced.blocks[1].vision.response_asset).decode()
    assert "fake-secret" not in evidence and '"usage"' in evidence
    store.save(enhanced)
    assert store.load(doc.document_id) == enhanced
    assert await adapter.enrich(enhanced, store) == enhanced
    assert len(calls) == 1
    stale = replace(enhanced, blocks=(enhanced.blocks[0], replace(
        enhanced.blocks[1], vision=replace(enhanced.blocks[1].vision, prompt_version="previous-version"),
    )))
    refreshed = await adapter.enrich(stale, store)
    assert len(calls) == 2
    assert refreshed.blocks[1].vision.prompt_version == enhanced.blocks[1].vision.prompt_version
    result = to_parse_result(DocumentProcessor(count_tokens=len, max_tokens=90).process(enhanced))
    assert any(c.doc_type == "image" and c.metadata["vision_generated"] is False for c in result.chunks)
    generated = [c for c in result.chunks if "新能源" in c.content]
    assert len(generated) > 1
    assert all(c.content.startswith("【视觉模型生成") and len(c.content) <= 90 for c in generated)
    assert all(c.metadata["vision_model"] == "fake-vision" and c.source_page == 1 for c in generated)
    # 历史证据没有vision字段仍然可加载。
    legacy = doc.to_dict()
    legacy["blocks"][1].pop("vision")
    store._document_path(doc.document_id).write_text(json.dumps(legacy), encoding="utf-8")
    assert store.load(doc.document_id) == doc


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "http", "json", "truncated", "schema", "wrong_field", "missing_uncertainties"])
async def test_single_image_failure_keeps_ocr_and_does_not_leak_error_body(tmp_path, caplog, failure):
    _, store, doc = sample(tmp_path)

    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("sensitive-provider-error", request=request)
        if failure == "http":
            return httpx.Response(401, text="sensitive-provider-error")
        if failure == "json":
            return httpx.Response(200, text="not json")
        payload = reply(finish="length" if failure == "truncated" else "stop")
        if failure == "schema":
            payload["choices"][0]["message"]["content"] = '{"kind":[],"summary":"x"}'
        if failure == "wrong_field":
            payload["choices"][0]["message"]["content"] = '{"type":"chart_object","summary":"x","uncertainties":[]}'
        if failure == "missing_uncertainties":
            payload["choices"][0]["message"]["content"] = '{"kind":"chart","summary":"x"}'
        return httpx.Response(200, json=payload)

    enhanced = await enricher(handler).enrich(doc, store)
    assert enhanced.blocks == doc.blocks
    assert enhanced.warnings[0].startswith("figure_vision:failed:figure0:")
    if failure == "truncated":
        assert enhanced.warnings[0].endswith(":output_truncated")
        record = store.load_quality_audit(doc.document_id)["figure_vision_responses"][0]
        assert record["status"] == "invalid" and record["error_code"] == "output_truncated"
    if failure == "wrong_field":
        assert enhanced.warnings[0].endswith(":invalid_kind")
        record = store.load_quality_audit(doc.document_id)["figure_vision_responses"][0]
        assert record["status"] == "invalid" and record["error_code"] == "invalid_kind"
    if failure == "missing_uncertainties":
        assert enhanced.warnings[0].endswith(":invalid_uncertainties")
        record = store.load_quality_audit(doc.document_id)["figure_vision_responses"][0]
        assert record["status"] == "invalid" and record["error_code"] == "invalid_uncertainties"
    assert "sensitive-provider-error" not in caplog.text
    result = DocumentProcessor(count_tokens=len).process(enhanced)
    assert any("原始OCR" in unit.content for unit in result.units)


@pytest.mark.asyncio
async def test_cost_limit_counts_failures_and_excludes_furniture(tmp_path):
    _, store, doc = sample(tmp_path, count=4)
    figures = list(doc.blocks)
    figures[1] = replace(figures[1], info=replace(figures[1].info, role="furniture"))
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    result = await enricher(handler, max_figures_per_document=1).enrich(replace(doc, blocks=tuple(figures)), store)
    assert len(calls) == 1
    assert result.warnings == ("figure_vision:failed:figure1:HTTPStatusError",
                               "figure_vision:limit:figure2", "figure_vision:limit:figure3")


@pytest.mark.asyncio
async def test_logo_classification_preserves_asset_but_omits_retrieval(tmp_path):
    _, store, doc = sample(tmp_path)
    enhanced = await enricher(lambda r: httpx.Response(200, json=reply(kind="logo"))).enrich(doc, store)
    processed = DocumentProcessor(count_tokens=len).process(enhanced)
    assert enhanced.blocks[1].asset == doc.blocks[1].asset
    assert not any(u.purpose == "figure" for u in processed.units)
    assert any(i.code == "vision_non_content_omitted" for i in processed.issues)


@pytest.mark.asyncio
async def test_formal_pdf_pipeline_persists_enrichment_and_marks_uncertainty(tmp_path):
    path, store, doc = sample(tmp_path)

    class Router:
        async def parse_document(self, request, *, store):
            return DocumentParseResult(doc, "disabled")

    adapter = enricher(lambda r: httpx.Response(200, json=reply()))
    service = DocumentParsingService(pdf_parser=Router(), other_parser=None, document_store=store,
                                    processor=DocumentProcessor(count_tokens=len), figure_enricher=adapter.enrich)
    result = await service.parse(ParseRequest(str(path)))
    assert store.load(doc.document_id).blocks[1].vision is not None
    assert store.load_quality_audit(doc.document_id)["status"] == "accepted_with_warnings"
    visual = [c for c in result.chunks if "新能源" in c.content]
    assert visual and all(c.metadata["quality_state"] == "uncertain" for c in visual)
    # 摘要响应丢失则隔离该图，防止生成文本脱离其审计记录。
    stored = store.load(doc.document_id)
    store._asset_path(stored.blocks[1].vision.response_asset).unlink()
    result = await service._finish_pdf(DocumentParseResult(stored, "disabled"))
    assert not any(c.doc_type == "image" for c in result.chunks)


@pytest.mark.asyncio
async def test_disabled_is_noop_and_configuration_has_separate_secret(tmp_path):
    _, store, doc = sample(tmp_path)
    def forbidden(request):
        raise AssertionError("disabled must not call API")
    adapter = FigureVisionEnricher(FigureVisionSettings(), transport=httpx.MockTransport(forbidden))
    assert await adapter.enrich(doc, store) is doc
    settings = KnowledgeSettings.from_env({"INGESTION_VISION_ENABLED": "true", "INGESTION_VISION_MAX_FIGURES": "2",
                                           "INGESTION_VISION_API_KEY": "fake-secret"})
    assert settings.ingestion.figure_vision.enabled
    assert settings.ingestion.figure_vision.max_figures_per_document == 2
    assert "fake-secret" not in repr(settings)
    with pytest.raises(ValueError):
        KnowledgeSettings.from_env({"INGESTION_VISION_MAX_FIGURES": "0"})


@pytest.mark.asyncio
async def test_thinking_disabled_is_explicitly_configurable(tmp_path):
    _, store, doc = sample(tmp_path)
    def handler(request):
        assert json.loads(request.content)["thinking"] == {"type": "disabled"}
        return httpx.Response(200, json=reply())
    result = await enricher(handler, thinking_mode="disabled").enrich(doc, store)
    assert result.blocks[1].vision is not None


@pytest.mark.asyncio
async def test_schema_retry_is_bounded_and_preserves_invalid_response(tmp_path):
    _, store, doc = sample(tmp_path)
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            payload = reply()
            payload["choices"][0]["message"]["content"] = '{"kind":"chart","summary":"趋势图"}'
            return httpx.Response(200, json=payload)
        assert "invalid_uncertainties" in calls[1]["messages"][1]["content"][0]["text"]
        return httpx.Response(200, json=reply())

    enhanced = await enricher(handler, schema_retries=1).enrich(doc, store)
    assert len(calls) == 2 and enhanced.blocks[1].vision is not None
    audit = store.load_quality_audit(doc.document_id)["figure_vision_responses"]
    assert [r["status"] for r in audit] == ["invalid", "valid"]


@pytest.mark.asyncio
async def test_schema_retry_stops_after_second_invalid_response(tmp_path):
    _, store, doc = sample(tmp_path)
    calls = []

    def handler(request):
        calls.append(request)
        payload = reply()
        payload["choices"][0]["message"]["content"] = '{"kind":"chart","summary":"趋势图"}'
        return httpx.Response(200, json=payload)

    enhanced = await enricher(handler, schema_retries=1).enrich(doc, store)
    assert len(calls) == 2 and enhanced.blocks[1].vision is None
    assert len(store.load_quality_audit(doc.document_id)["figure_vision_responses"]) == 2
