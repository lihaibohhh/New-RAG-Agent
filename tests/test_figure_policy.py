"""图片选择必须在付费调用前生效，同时保留原始证据和有效检索文字。"""

import base64
from dataclasses import replace
import json
from pathlib import Path

import httpx
import pytest

from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentParseResult, DocumentProcessor, FigureBlock, FigureContextLink, JsonDocumentStore, OcrSpan,
    ParsedDocument, RelatedContext, SourceRegion, TextBlock,
)
from knowledge.ingestion.document_processing.figure_policy import (
    annotate_figure_noise, figure_decisions,
)
from knowledge.ingestion.document_processing.noise import suppression_reason
from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context
from knowledge.ingestion.parsing import DocumentParsingService
from knowledge.settings import FigureVisionSettings


@pytest.fixture
def store(tmp_path):
    return JsonDocumentStore(tmp_path / "evidence")


def figure(store, identifier, *, title="", ocr="", body="", page=1, box=(.1, .2, .8, .6)):
    asset = store.save_asset(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jA1sAAAAASUVORK5CYII="
    ), media_type="image/png")
    texts = []
    for suffix, value, role in (("title", title, "caption"), ("body", body, "body")):
        if value:
            texts.append(TextBlock(BlockInfo(identifier+suffix, "doc", (SourceRegion(page),), role=role), value))
    block = FigureBlock(BlockInfo(identifier, "doc", (SourceRegion(page, box),), role="body"),
                        asset, (OcrSpan(ocr),) if ocr else (),
                        RelatedContext(title_ids=(identifier+"title",) if title else (),
                                       text_ids=(identifier+"body",) if body else ()))
    return (*texts, block)


def document(*groups, pages=3):
    return ParsedDocument("doc", "report.pdf", "fake", tuple(b for group in groups for b in group), page_count=pages)


def adapter(handler, **options):
    return FigureVisionEnricher(FigureVisionSettings(
        enabled=True, model="fake", schema_retries=0, **options,
    ), transport=httpx.MockTransport(handler))


def response(request):
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps({"kind": "diagram", "summary": "图中描述业务流程", "uncertainties": []})}}]})


@pytest.mark.parametrize("ocr", ["Logo", "公司标识", "二维码", "扫码关注公众号"])
@pytest.mark.asyncio
async def test_explicit_noise_is_filtered_before_api_and_index_but_source_survives(store, ocr):
    doc = document(figure(store, "noise", ocr=ocr))
    def forbidden(request):
        pytest.fail("noise must not incur API cost")
    result = await adapter(forbidden).enrich(doc, store)
    assert result.blocks[0].asset == doc.blocks[0].asset
    assert result.blocks[0].info.regions == doc.blocks[0].info.regions
    assert result.blocks[0].ocr_spans == doc.blocks[0].ocr_spans
    assert suppression_reason(result.blocks[0]) == "explicit_non_content"
    processed = DocumentProcessor(count_tokens=len).process(doc)
    assert not processed.units
    assert DocumentProcessor(count_tokens=len).process(processed.document) == processed
    assert store.load_quality_audit("doc")["figure_vision_selection"]["api_calls"] == 0


def test_repeated_margin_needs_distinct_pages_and_preserves_interior_business_chart(store):
    doc = document(*(figure(store, f"m{p}", ocr="示例研究机构", page=p, box=(.1, .01, .3, .05))
                     for p in (1, 2, 3)),
                   figure(store, "chart", title="图1：行业趋势", ocr="示例研究机构", box=(.1, .4, .3, .44)))
    assert [d.action for d in figure_decisions(doc)] == ["noise", "noise", "noise", "enhance"]
    same_page = replace(doc, blocks=tuple(replace(b, info=replace(b.info, regions=(SourceRegion(1, b.info.regions[0].bbox),)))
                                         for b in doc.blocks))
    assert not any(d.action == "noise" for d in figure_decisions(same_page))


def test_nearby_unassociated_business_caption_prevents_early_false_filter(store):
    group = figure(store, "keep", ocr="二维码", box=(.1, .2, .5, .5))
    caption = TextBlock(BlockInfo("caption", "doc", (SourceRegion(1, (.1, .16, .5, .19)),), role="caption"),
                        "图1：二维码支付入口及验证流程")
    assert figure_decisions(document(group, (caption,)))[0].action != "noise"


@pytest.mark.parametrize("title,ocr,body", [
    ("图12：2020—2025年新能源汽车销量及渗透率", "", ""),
    ("技术架构", "请求进入业务系统后进行身份校验并查询知识库随后生成答案返回用户", ""),
    ("技术架构", "", "该系统通过身份校验后检索知识库并将结果交给模型生成答案。" * 4),
])
@pytest.mark.asyncio
async def test_existing_search_text_avoids_api_and_remains_indexed(store, title, ocr, body):
    doc = document(figure(store, "searchable", title=title, ocr=ocr, body=body))
    def forbidden(request):
        pytest.fail("sufficient text must not incur API cost")
    enhanced = await adapter(forbidden).enrich(doc, store)
    assert figure_decisions(enhanced)[0].action == "original_text"
    assert any("searchable" in u.block_ids for u in DocumentProcessor(count_tokens=len).process(enhanced).units)


@pytest.mark.asyncio
async def test_priority_cap_failure_accounting_and_audit(store):
    doc = document(figure(store, "first", title="图1：行业趋势"),
                   figure(store, "important", title="图2：技术架构", body="该图展示知识检索的调用链路。"),
                   figure(store, "last", title="图3：业务流程"))
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(503)
    enhanced = await adapter(handler, max_figures_per_document=1).enrich(doc, store)
    assert len(calls) == 1 and "调用链路" in calls[0]["messages"][1]["content"][0]["text"]
    audit = store.load_quality_audit("doc")["figure_vision_selection"]
    assert audit["selected"] == ["important"] and audit["api_calls"] == 1
    assert sum(":limit:" in warning for warning in enhanced.warnings) == 2
    assert [b.info.block_id for b in enhanced.blocks] == [b.info.block_id for b in doc.blocks]


@pytest.mark.asyncio
async def test_small_important_image_is_enhanced_but_unanchored_image_is_retained(store):
    doc = document(figure(store, "small", title="图1：技术架构", box=(.1, .3, .15, .34)),
                   figure(store, "unknown"))
    result = await adapter(response).enrich(doc, store)
    figures = [b for b in result.blocks if isinstance(b, FigureBlock)]
    assert figures[0].vision is not None
    assert figures[1].vision is None and figures[1].asset == doc.blocks[-1].asset
    assert figure_decisions(result)[1].action == "defer"


@pytest.mark.asyncio
async def test_failed_local_image_load_reserves_slot_without_counting_http_call(store):
    doc = document(figure(store, "missing", title="图1：技术架构"),
                   figure(store, "later", title="图2：行业趋势"))
    store._asset_path(doc.blocks[1].asset).unlink()
    def forbidden(request):
        pytest.fail("missing image must not send an API request")
    result = await adapter(forbidden, max_figures_per_document=1).enrich(doc, store)
    audit = store.load_quality_audit("doc")["figure_vision_selection"]
    assert audit["selected"] == ["missing"] and audit["api_calls"] == 0
    assert any("failed:missing:FileNotFoundError" in w for w in result.warnings)
    assert "figure_vision:limit:later" in result.warnings


def test_noise_marking_is_recomputed_when_business_caption_is_added(store):
    doc = annotate_figure_noise(document(figure(store, "qr", ocr="二维码")))
    title = TextBlock(BlockInfo("title", "doc", role="caption"), "图1：二维码支付鉴权流程")
    block = replace(doc.blocks[0], context=RelatedContext(title_ids=("title",)))
    corrected = annotate_figure_noise(replace(doc, blocks=(title, block)))
    assert not suppression_reason(corrected.blocks[1])


def test_noise_caption_cannot_override_substantive_ocr(store):
    doc = document(figure(store, "keep", title="二维码", ocr="主营业务收入同比增长，来自线上扫码支付"))
    assert figure_decisions(doc)[0].action != "noise"


def test_native_parser_heading_can_be_a_real_figure_caption(store):
    title, block = figure(store, "chart", title="全球商品出口贸易总额（2020—2025年）")
    title = replace(title, info=replace(title.info, role="heading"))
    block = replace(block, context_links=(FigureContextLink(title.info.block_id, "title", "layout"),))
    assert figure_decisions(document((title, block)))[0].action == "original_text"
    # 共享章节没有图题关系，不能据此认定图片已可检索。
    shared = replace(block, context=replace(block.context, layout_ids=(title.info.block_id,)), context_links=())
    assert figure_decisions(document((title, shared)))[0].action == "defer"


def test_unconfirmed_cover_mark_is_deferred_without_being_hard_filtered(store):
    doc = document(figure(store, "brand", ocr="某某研究机构", box=(.1, .02, .3, .06)))
    assert figure_decisions(doc)[0].reason == "unconfirmed_margin"
    assert not suppression_reason(annotate_figure_noise(doc).blocks[0])


def test_short_brand_text_and_repeated_axis_letters_do_not_prove_business_value(store):
    doc = document(figure(store, "brand", ocr="某某研究机构"),
                   figure(store, "axis", ocr="Q1 Q2 Q3 Q4 " * 20))
    assert all(d.action == "defer" for d in figure_decisions(doc))


@pytest.mark.asyncio
async def test_reviewed_candidates_keep_evidence_without_paid_calls(store):
    cases = json.loads((Path(__file__).parent / "fixtures/figure_candidate_review.json").read_text(encoding="utf-8"))["cases"]
    doc = document(*(figure(store, case["id"], title=case["title"], ocr=case["ocr"]) for case in cases))
    def forbidden(request):
        pytest.fail("reviewed candidates do not need a paid description")
    result = await adapter(forbidden).enrich(doc, store)
    decisions = {d.block_id: d for d in figure_decisions(result)}
    assert all(decisions[c["id"]].action != "enhance" for c in cases)
    assert all(decisions[i].action == "original_text" for i in ("V001", "V002", "V007"))
    assert all(decisions[i].action == "defer" for i in ("V003", "V004", "V005", "V006"))
    assert len(result.blocks) == len(doc.blocks)


@pytest.mark.parametrize("case", json.loads(
    (Path(__file__).parent / "fixtures/figure_defer_review.json").read_text(encoding="utf-8")
)["cases"], ids=lambda case: case["id"])
@pytest.mark.asyncio
async def test_complete_pdf_deferred_review_avoids_paid_calls_and_keeps_evidence(store, case):
    doc = document(figure(store, case["id"], title=case["title"], body=case["body"],
                          ocr=case["ocr"], page=case["page"], box=tuple(case["bbox"])),
                   pages=case["page"])
    def forbidden(request):
        pytest.fail("reviewed non-data image must not incur a vision request")
    result = await adapter(forbidden).enrich(doc, store)
    assert figure_decisions(result)[0].action == case["expected_action"]
    assert result.blocks == doc.blocks
    audit = store.load_quality_audit("doc")["figure_vision_selection"]
    assert audit["selected"] == [] and audit["api_calls"] == 0


@pytest.mark.asyncio
async def test_named_business_steps_with_generic_title_need_no_paid_description(store):
    doc = document(figure(store, "flow", title="业务流程", ocr="采购 物流 销售 仓储 全链路数据闭环打通"))
    def forbidden(request):
        pytest.fail("existing business steps already supply search terms")
    result = await adapter(forbidden).enrich(doc, store)
    assert figure_decisions(result)[0].action == "original_text"
    assert any("全链路数据闭环" in u.content for u in DocumentProcessor(count_tokens=len).process(result).units)


@pytest.mark.asyncio
async def test_data_chart_has_priority_over_weak_business_diagram(store):
    doc = document(figure(store, "diagram", title="技术架构", body="该图展示知识检索的调用链路。"),
                   figure(store, "stat", title="行业趋势", ocr="收入 20%"))
    await adapter(response, max_figures_per_document=1).enrich(doc, store)
    assert store.load_quality_audit("doc")["figure_vision_selection"]["selected"] == ["stat"]


@pytest.mark.asyncio
async def test_formal_pipeline_filters_before_context_render_even_with_vision_disabled(store, tmp_path, monkeypatch):
    import fitz

    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    doc = replace(document(figure(store, "qr", ocr="二维码"), pages=1),
                  source_pdf=store.reference_source_pdf(path),
                  raw_parse_asset=store.save_asset(b"{}", media_type="application/json"))
    def forbidden(*args, **kwargs):
        pytest.fail("noise must not render a context image")
    monkeypatch.setattr("knowledge.ingestion.infrastructure.parsing.figure_context.crop_preview", forbidden)
    async def context(document, store):
        assert suppression_reason(document.blocks[0]) == "explicit_non_content"
        return await enrich_figure_context(document, store)
    service = DocumentParsingService(pdf_parser=None, other_parser=None, document_store=store,
                                    processor=DocumentProcessor(count_tokens=len), context_enricher=context)
    result = await service._finish_pdf(DocumentParseResult(doc, "disabled"))
    assert not result.chunks and result.skip_reason == "noise_only"
    audit = store.load_quality_audit("doc")
    assert audit["figure_selection"]["decisions"][0]["action"] == "noise"
    assert "figure_vision_responses" not in audit
    assert store.load("doc").blocks[0].context_view is None
