"""图片延迟生成、来源边界及缓存/并发预算的离线回归。"""

import asyncio
import base64
from dataclasses import replace
from io import BytesIO
import json
import sys

import fakeredis.aioredis
import httpx
import pytest
from PIL import Image

from knowledge.contracts import KnowledgeNotReadyError, KnowledgeValidationError
from knowledge.foundation.pdf_images import PdfCropRef, render_pdf_crop
from knowledge.ingestion.document_processing import DocumentProcessor, JsonDocumentStore
from knowledge.ingestion.infrastructure.parsing.docling_document import adapt_docling_document
from knowledge.ingestion.infrastructure.parsing.local_pdf import LocalPdfParserAdapter
from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.quality import assess_document_quality
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context
from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
from knowledge.rag.infrastructure.image_rendering import ImageRenderService
from knowledge.settings import FigureVisionSettings, ImageEvidenceSettings, KnowledgeSettings
from tests.test_figure_context import fixture as figure_fixture
from tests.test_page_evidence_loop import setup
from tests.test_structured_pdf_adapters import native_payload, pdf_path as pdf_fixture


@pytest.fixture
def pdf_path(tmp_path):
    return pdf_fixture.__wrapped__(tmp_path)


def reference(path, store=None):
    store = store or JsonDocumentStore(path.parent / "evidence")
    source = store.reference_source_pdf(path)
    return PdfCropRef(source.relative_path, source.sha256, source.size_bytes,
                      source.root_path, 1, (.1, .5, .267, .625))


@pytest.mark.asyncio
@pytest.mark.parametrize("parser", ["local", "docling"])
async def test_ingestion_retains_content_without_generating_images(pdf_path, tmp_path, monkeypatch, parser):
    import fitz

    eager = JsonDocumentStore(tmp_path / "eager")
    deferred = JsonDocumentStore(tmp_path / "deferred", defer_images=True)
    request = ParseRequest(str(pdf_path))

    async def parse(store):
        if parser == "local":
            return await LocalPdfParserAdapter().parse_document(request, store=store)
        return adapt_docling_document(request, native_payload(), store=store)

    original = await parse(eager)

    def forbidden(*args, **kwargs):
        raise AssertionError("延迟建库/质检不得生成图片")

    monkeypatch.setattr(fitz.Page, "get_pixmap", forbidden)
    document = await parse(deferred)
    deferred.save(document)
    assert deferred.load(document.document_id) == document
    images = [b.asset for b in document.blocks if b.kind in {"figure", "table"} and b.asset]
    assert images and all(isinstance(asset, PdfCropRef) for asset in images)
    assert not list(deferred.root.rglob("*.png"))
    # 质检仍读取并核验原PDF及表格结构，但不能重新生成全部图像。
    assert assess_document_quality(document, deferred).status == assess_document_quality(original, eager).status
    processor = DocumentProcessor(count_tokens=len)
    before = processor.process(original)
    after = processor.process(document)
    assert [(u.unit_id, u.content) for u in before.units] == [(u.unit_id, u.content) for u in after.units]


@pytest.mark.asyncio
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
async def test_deferred_crop_preserves_rotated_coordinates(pdf_path, tmp_path, rotation):
    import fitz

    target = tmp_path / f"rotated-{rotation}.pdf"
    with fitz.open(pdf_path) as pdf:
        pdf[0].set_rotation(rotation)
        pdf.save(target)
    store = JsonDocumentStore(tmp_path / "evidence", defer_images=True)
    doc = await LocalPdfParserAdapter().parse_document(ParseRequest(str(target)), store=store)
    figure = next(b for b in doc.blocks if b.kind == "figure")
    service = ImageRenderService(ImageEvidenceSettings(), source_root=tmp_path)
    try:
        raw = await service.render(figure.asset)
        with Image.open(BytesIO(raw)) as image:
            r, g, b = image.getpixel((image.width // 2, image.height // 2))
            assert r > 220 and g < 30 and b < 30
    finally:
        await service.close()
    assert not list(store.root.rglob("*.png"))


@pytest.mark.asyncio
async def test_same_image_requests_share_render_and_redis_cache(pdf_path, monkeypatch):
    client = fakeredis.aioredis.FakeRedis()
    service = ImageRenderService(ImageEvidenceSettings(), redis_client=client)
    crop = reference(pdf_path)
    calls = 0
    original = service._render

    async def counted(ref):
        nonlocal calls
        calls += 1
        return await original(ref)

    monkeypatch.setattr(service, "_render", counted)
    try:
        outputs = await asyncio.gather(*(service.render(crop) for _ in range(12)))
        assert calls == 1 and len(set(outputs)) == 1
        assert await service.render(crop) == outputs[0] and calls == 1
        assert 0 < await client.ttl(service.cache_key(crop)) <= 900
        # 新实例也能使用Redis缓存；缓存只包含图片，无调用方anchor上下文。
        other = ImageRenderService(ImageEvidenceSettings(), redis_client=client)
        monkeypatch.setattr(other, "_render", counted)
        try:
            assert await other.render(crop) == outputs[0] and calls == 1
        finally:
            await other.close()
        # 损坏的缓存必须回源，不能作为证据返回。
        await client.set(service.cache_key(crop), b"corrupt")
        assert await service.render(crop) == outputs[0] and calls == 2
        # 即使命中缓存，源PDF被同大小修改也必须拒绝。
        data = pdf_path.read_bytes()
        pdf_path.write_bytes(data.replace(b"Financial", b"FinanciaX", 1) if b"Financial" in data
                             else data[:-1] + bytes([data[-1] ^ 1]))
        with pytest.raises(ValueError, match="指纹"):
            await service.render(crop)
    finally:
        await service.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_queue_bound_and_cancelled_waiter_do_not_cancel_shared_render(pdf_path, monkeypatch):
    service = ImageRenderService(ImageEvidenceSettings(max_pending=1, workers=1))
    crop = reference(pdf_path)
    entered, finish = asyncio.Event(), asyncio.Event()
    raw = render_pdf_crop(crop)

    async def blocked(ref):
        entered.set()
        await finish.wait()
        return raw

    monkeypatch.setattr(service, "_render", blocked)
    first = asyncio.create_task(service.render(crop))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        follower = asyncio.create_task(service.render(crop))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(KnowledgeNotReadyError, match="队列"):
            await service.render(replace(crop, bbox=(.2, .5, .3, .6)))
        finish.set()
        assert await follower == raw
    finally:
        finish.set()
        await service.close()


@pytest.mark.asyncio
async def test_redis_failure_falls_back_to_bounded_renderer(pdf_path):
    class BrokenRedis:
        async def get(self, key):
            raise ConnectionError("offline")

        async def set(self, *args, **kwargs):
            raise ConnectionError("offline")

    service = ImageRenderService(ImageEvidenceSettings(), redis_client=BrokenRedis())
    try:
        assert (await service.render(reference(pdf_path))).startswith(b"\x89PNG")
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_different_images_obey_worker_limit(pdf_path, monkeypatch):
    service = ImageRenderService(ImageEvidenceSettings(workers=2, max_pending=8))
    crop = reference(pdf_path)
    raw = render_pdf_crop(crop)
    release, full = asyncio.Event(), asyncio.Event()
    active, peak = 0, 0

    async def blocked(ref):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            full.set()
        await release.wait()
        active -= 1
        return raw

    monkeypatch.setattr(service, "_render", blocked)
    tasks = [asyncio.create_task(service.render(replace(crop, bbox=(.01 * i, .1, .5, .5))))
             for i in range(5)]
    try:
        await asyncio.wait_for(full.wait(), 3)
        assert peak == 2
        release.set()
        assert len(await asyncio.gather(*tasks)) == 5
        assert peak == 2
    finally:
        release.set()
        await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_timeout_and_shutdown_reap_actual_child_process(pdf_path, monkeypatch, shutdown):
    service = ImageRenderService(ImageEvidenceSettings(timeout=.2 if not shutdown else 20))
    original = asyncio.create_subprocess_exec
    processes = []
    started = asyncio.Event()

    async def slow_worker(*args, **kwargs):
        process = await original(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
        processes.append(process)
        started.set()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_worker)
    task = asyncio.create_task(service.render(reference(pdf_path)))
    try:
        await asyncio.wait_for(started.wait(), 3)
        if shutdown:
            await service.close()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(KnowledgeNotReadyError, match="超时"):
                await task
        assert processes[0].returncode is not None
    finally:
        await service.close()


def test_crop_profile_and_source_versions_change_cache_key(pdf_path):
    ref = reference(pdf_path)
    one = ImageRenderService(ImageEvidenceSettings(dpi=144))
    two = ImageRenderService(ImageEvidenceSettings(dpi=200))
    assert one.cache_key(ref) != two.cache_key(ref)
    assert one.cache_key(ref) != one.cache_key(replace(ref, source_sha256="0" * 64))
    assert one.cache_key(ref) != one.cache_key(replace(ref, bbox=(.1, .1, .3, .3)))


@pytest.mark.asyncio
async def test_deferred_reader_keeps_authorization_and_source_binding(pdf_path, tmp_path):
    store, doc, _, anchor, reader, _ = setup(tmp_path)
    source = store.reference_source_pdf(pdf_path)
    crop = reference(pdf_path, store)
    crop = replace(crop, bbox=(.1, .1, .9, .9))
    figure = next(b for b in doc.blocks if b.info.block_id == "residential")
    doc = replace(doc, source_pdf=source, blocks=tuple(
        replace(b, asset=crop) if b is figure else b for b in doc.blocks))
    store.save(doc)
    try:
        result = await reader.figure(anchor, "residential")
        assert result.asset_id == crop.asset_id and result.anchor_chunk_id == anchor
        assert base64.b64decode(result.image_base64).startswith(b"\x89PNG")
        with pytest.raises(KnowledgeValidationError):
            await reader.figure(anchor, "foreign_page")
        payload = doc.to_dict()
        block = next(b for b in payload["blocks"] if b["info"]["block_id"] == "residential")
        block["asset"]["source_sha256"] = "0" * 64
        from knowledge.foundation.document_artifacts import document_path

        document_path(store.root, doc.document_id).write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="来源"):
            await reader.figure(anchor, "residential")
    finally:
        await reader.close()


@pytest.mark.parametrize("bbox", [(0, 0, float("nan"), 1), (0, 0, 0, 1), (-.1, 0, 1, 1)])
def test_invalid_coordinates_are_rejected(pdf_path, bbox):
    with pytest.raises(ValueError, match="坐标"):
        replace(reference(pdf_path), bbox=bbox).validate()


def test_source_path_cannot_escape_configured_root(pdf_path, tmp_path):
    ref = replace(reference(pdf_path), relative_path="../report.pdf")
    with pytest.raises(ValueError, match="路径"):
        render_pdf_crop(ref, source_root=tmp_path)


def test_render_budget_applies_before_rasterization(pdf_path):
    raw = render_pdf_crop(replace(reference(pdf_path), bbox=(0, 0, 1, 1)),
                          dpi=300, max_edge=400, max_pixels=80_000)
    with Image.open(BytesIO(raw)) as image:
        assert max(image.size) <= 400 and image.width * image.height <= 80_000


def test_image_settings_are_loaded_and_validated():
    config = KnowledgeSettings.from_env({"IMAGE_RENDER_DPI": "200", "IMAGE_RENDER_WORKERS": "1",
                                         "IMAGE_CACHE_REDIS_URL": "redis://cache:6379/0"})
    assert config.ingestion.image_storage == "deferred"
    assert config.rag.images.dpi == 200 and config.rag.images.workers == 1
    assert config.rag.images.cache_url == "redis://cache:6379/0"
    assert "redis://cache" not in repr(config.rag.images)


def test_eager_and_deferred_storage_comparison(tmp_path):
    """使用不可压缩图片确认节省来自删除派生像素，而非删掉正文证据。"""
    import fitz
    import random

    source = tmp_path / "report.pdf"
    image = Image.frombytes("RGB", (800, 500), random.Random(42).randbytes(800 * 500 * 3))
    stream = BytesIO()
    image.save(stream, format="PNG")
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_image(fitz.Rect(60, 400, 160, 500), stream=stream.getvalue())
        pdf.save(source)
    stores = [JsonDocumentStore(tmp_path / name, defer_images=deferred)
              for name, deferred in [("eager", False), ("deferred", True)]]
    for store in stores:
        doc = adapt_docling_document(ParseRequest(str(source)), native_payload(), store=store)
        store.save(doc)
    eager_bytes, deferred_bytes = [sum(p.stat().st_size for p in store.root.rglob("*") if p.is_file())
                                   for store in stores]
    assert list(stores[0].root.rglob("*.png"))
    assert not list(stores[1].root.rglob("*.png"))
    assert deferred_bytes < eager_bytes
    assert stores[0].load(doc.document_id).raw_parse_asset == stores[1].load(doc.document_id).raw_parse_asset


@pytest.mark.asyncio
async def test_context_and_vision_use_deferred_images_without_persisting_png(tmp_path):
    path, original_store, doc = figure_fixture(tmp_path)
    store = JsonDocumentStore(tmp_path / "deferred", defer_images=True)
    source = store.reference_source_pdf(path)
    raw_asset = store.save_asset(original_store.load_asset(doc.raw_parse_asset), media_type="application/json")
    doc = replace(doc, source_pdf=source, raw_parse_asset=raw_asset, blocks=tuple(
        replace(b, asset=store.reference_crop(str(path), b.info.regions[0].page, b.info.regions[0].bbox))
        if b.kind == "figure" else b for b in doc.blocks))
    doc = await enrich_figure_context(doc, store)
    assert all(isinstance(b.context_view.asset, PdfCropRef) for b in doc.blocks if b.kind == "figure")
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"kind": "chart", "summary": "指标变化", "uncertainties": []})}}]})

    vision = FigureVisionEnricher(FigureVisionSettings(enabled=True, model="fake"),
                                 transport=httpx.MockTransport(handler))
    enriched = await vision.enrich(doc, store)
    store.save(enriched)
    assert store.load(doc.document_id) == enriched
    assert len(calls) == 4
    assert all(b.vision.input_asset_id == b.context_view.asset.asset_id
               for b in enriched.blocks if b.kind == "figure")
    assert not list(store.root.rglob("*.png"))
    assert assess_document_quality(enriched, store).accepted
    await vision.enrich(enriched, store)
    assert len(calls) == 4
