"""四联图、原生引用优先及关联证据完整性的离线回归。"""

from dataclasses import replace
import json

import httpx
import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentParseResult, DocumentProcessor, DocumentValidationError, FigureBlock,
    JsonDocumentStore, ParsedDocument, RelatedContext, SourceRegion, TextBlock, to_parse_result,
)
from knowledge.ingestion.document_processing.figure_context import associate_figure_context, context_view_region
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context
from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
from knowledge.ingestion.parsing import DocumentParsingService
from knowledge.settings import FigureVisionSettings, IngestionSettings
from knowledge.ingestion.runtime import LocalIngestionService


def fixture(tmp_path):
    import fitz

    store = JsonDocumentStore(tmp_path / "evidence")
    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page(width=800, height=600)
        page.insert_text((60, 80), "offline fixture")
        pdf.save(path)
        asset = store.save_asset(page.get_pixmap().tobytes("png"), media_type="image/png")
    def info(identifier, box, role="body", page=1):
        return BlockInfo(identifier, "report", (SourceRegion(page, box),), role=role)
    blocks = []
    for name, x0, x1, top in [("a", .06, .46, .33), ("b", .51, .95, .33),
                               ("c", .06, .46, .66), ("d", .51, .95, .66)]:
        bottom = top + .23
        blocks.extend([
            TextBlock(info(name + "_title", (x0 + .05, top - .04, x1 - .04, top - .015), "heading"),
                      f"{name}图标题"),
            FigureBlock(info(name, (x0, top, x1, bottom)), asset),
            TextBlock(info(name + "_legend", (x0 + .02, bottom + .01, x1 - .02, bottom + .025)),
                      f"{name}面积（万㎡）左轴；同比yoy右轴"),
        ])
    blocks.extend([
        TextBlock(info("source", (.06, .95, .50, .97), "furniture"), "数据来源：国家统计局，机构整理"),
        TextBlock(info("footer", (.06, .98, .80, .99), "furniture"), "请务必阅读免责声明"),
        TextBlock(info("prose", (.06, .12, .90, .25)), "正文介绍整页图表，不自动认作图题"),
    ])
    document = ParsedDocument("report", "report.pdf", "fake", tuple(blocks), page_count=1,
                              source_pdf=store.reference_source_pdf(path),
                              raw_parse_asset=store.save_asset(b'{}', media_type="application/json"))
    return path, store, document


def figures(document):
    return {b.info.block_id: b for b in document.blocks if isinstance(b, FigureBlock)}


def test_four_panels_have_separate_titles_legends_and_shared_source(tmp_path):
    _, _, document = fixture(tmp_path)
    linked = associate_figure_context(document)
    assert associate_figure_context(linked) == linked
    assert all(not b.context_links for b in figures(document).values())
    for name, figure in figures(linked).items():
        assert figure.context.title_ids == (name + "_title",)
        assert set(figure.context.text_ids) == {name + "_legend", "source"}
        assert all(link.method == "layout" for link in figure.context_links)
        assert figure.asset == figures(document)[name].asset
        region, ids, boundary_ids = context_view_region(linked, figure)
        assert set(ids) == {name + "_title", name + "_legend"}
        assert name + "_title" in boundary_ids
        assert "source" not in ids and region.bbox[3] < .94
        # 左侧图不扩大到右侧绘图区。
        if name in {"a", "c"}:
            assert region.bbox[2] < .51


def test_explicit_title_wins_even_when_geometrically_nearer_to_other_panel(tmp_path):
    _, _, document = fixture(tmp_path)
    blocks = tuple(replace(b, context=RelatedContext(title_ids=("a_title",))) if b.info.block_id == "b" else b
                   for b in document.blocks)
    result = figures(associate_figure_context(replace(document, blocks=blocks)))
    assert result["a"].context.title_ids == ()
    assert result["b"].context.title_ids == ("a_title",)
    assert next(link for link in result["b"].context_links if link.text_id == "a_title").method == "native"


def test_ambiguous_wide_heading_body_and_other_page_do_not_attach(tmp_path):
    _, _, document = fixture(tmp_path)
    ambiguous = TextBlock(BlockInfo("ambiguous", "report", (SourceRegion(1, (.05, .27, .96, .31)),),
                                    role="heading"), "全页标题")
    other_page = TextBlock(BlockInfo("other", "report", (SourceRegion(2, (.10, .29, .40, .31)),),
                                     role="heading"), "另一页标题")
    result = associate_figure_context(replace(document, blocks=(*document.blocks, ambiguous, other_page), page_count=2))
    assert all(not {"ambiguous", "prose", "footer", "other"}.intersection(
        (*f.context.title_ids, *f.context.text_ids)) for f in figures(result).values())


def test_equal_distance_candidates_abstain_and_neighbor_padding_does_not_steal_axis(tmp_path):
    _, _, document = fixture(tmp_path)
    original = figures(document)["a"]
    duplicate = replace(original, info=replace(original.info, block_id="duplicate"))
    ambiguous = figures(associate_figure_context(replace(document, blocks=(*document.blocks, duplicate))))
    assert not ambiguous["a"].context.title_ids and not ambiguous["duplicate"].context.title_ids
    assert "a_legend" not in ambiguous["a"].context.text_ids
    extended = replace(document, blocks=tuple(
        replace(b, info=replace(b.info, regions=(SourceRegion(1, (.20, .57, .48, .585)),)))
        if b.info.block_id == "a_legend" else b for b in document.blocks))
    linked = associate_figure_context(extended)
    left = context_view_region(linked, figures(linked)["a"])[0].bbox
    right = context_view_region(linked, figures(linked)["b"])[0].bbox
    assert left[2] >= .494 and right[0] >= .50 and left[2] < right[0]


def test_paired_titles_recover_missing_axis_and_remove_neighbor_margin_without_replacing_original(tmp_path):
    _, _, document = fixture(tmp_path)
    boxes = {"c": (.06, .66, .468, .89), "d": (.462, .66, .95, .89)}
    blocks = tuple(replace(b, info=replace(b.info, regions=(SourceRegion(1, boxes[b.info.block_id]),)))
                   if b.info.block_id in boxes else b for b in document.blocks)
    linked = associate_figure_context(replace(document, blocks=blocks))
    left = context_view_region(linked, figures(linked)["c"])
    right = context_view_region(linked, figures(linked)["d"])
    assert left[0].bbox[2] >= .49 and right[0].bbox[0] >= .50
    assert left[0].bbox[2] < right[0].bbox[0]
    assert set(right[2]) == {"c_title", "d_title"}
    assert figures(linked)["d"].asset == figures(document)["d"].asset


def test_unequal_caption_lengths_do_not_cut_disjoint_plot_axes(tmp_path):
    _, _, document = fixture(tmp_path)
    boxes = {"a_title": (.06, .29, .12, .31), "b_title": (.51, .29, .70, .31)}
    document = replace(document, blocks=tuple(
        replace(b, info=replace(b.info, regions=(SourceRegion(1, boxes[b.info.block_id]),)))
        if b.info.block_id in boxes else b for b in document.blocks))
    linked = associate_figure_context(document)
    left = figures(linked)["a"]
    right = figures(linked)["b"]
    region, _, _ = context_view_region(linked, left)
    assert region.bbox[2] >= left.info.regions[0].bbox[2]
    assert region.bbox[2] < right.info.regions[0].bbox[0]
    assert left.asset == figures(document)["a"].asset


@pytest.mark.asyncio
async def test_extended_view_roundtrip_and_context_not_lost_in_chunks(tmp_path):
    _, store, document = fixture(tmp_path)
    linked = await enrich_figure_context(document, store)
    store.save(linked)
    assert store.load(document.document_id) == linked
    for name, figure in figures(linked).items():
        assert figure.context_view is not None
        assert store.load_asset(figure.context_view.asset)
        assert figure.asset == figures(document)[name].asset
    result = to_parse_result(DocumentProcessor(count_tokens=len, max_tokens=240).process(linked))
    for name in "abcd":
        entries = [c for c in result.chunks if name in json.loads(c.metadata["block_ids_json"])]
        text = "\n".join(c.content for c in entries)
        assert all(term in text for term in (name + "图标题", "万㎡", "yoy", "国家统计局", "版面关联"))
        assert all(len(c.content) <= 240 for c in entries)
        assert all(set(json.loads(c.metadata["asset_ids_json"])) == {
            figures(linked)[name].asset.asset_id, figures(linked)[name].context_view.asset.asset_id,
        } for c in entries)
    assert not any("请务必" in c.content for c in result.chunks)


@pytest.mark.asyncio
async def test_formal_pipeline_orders_context_before_vision_and_invalidates_old_cache(tmp_path):
    path, store, document = fixture(tmp_path)
    calls = []
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert "万㎡" in body["messages"][1]["content"][0]["text"]
        assert "国家统计局" in body["messages"][1]["content"][0]["text"]
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "kind": "chart", "summary": "面积与同比变化", "uncertainties": [],
        })}}]})
    adapter = FigureVisionEnricher(FigureVisionSettings(enabled=True, model="fake"), transport=httpx.MockTransport(handler))
    class Router:
        async def parse_document(self, request, *, store):
            return DocumentParseResult(document, "disabled")
    service = DocumentParsingService(pdf_parser=Router(), other_parser=None, document_store=store,
                                    processor=DocumentProcessor(count_tokens=len),
                                    context_enricher=enrich_figure_context, figure_enricher=adapter.enrich)
    result = await service.parse(ParseRequest(str(path)))
    saved = store.load(document.document_id)
    assert len(calls) == 4 and result.chunks
    assert all(f.vision.input_asset_id == f.context_view.asset.asset_id for f in figures(saved).values())
    assert all(c.metadata["quality_state"] == "uncertain" for c in result.chunks if c.doc_type == "image")
    await adapter.enrich(saved, store)
    assert len(calls) == 4
    # 原图、模型不变，但上下文文字发生变化时必须重新解释。
    changed = replace(saved, blocks=tuple(replace(b, text=b.text + "修订") if b.info.block_id == "a_title" else b
                                         for b in saved.blocks))
    await adapter.enrich(changed, store)
    assert len(calls) == 5


def test_runtime_injects_context_completion_even_when_vision_disabled():
    parser = LocalIngestionService._build_document_parser(IngestionSettings())
    assert parser._context_enricher is enrich_figure_context
    assert parser._figure_enricher is None


def test_layout_link_cannot_point_to_another_page(tmp_path):
    _, _, document = fixture(tmp_path)
    linked = associate_figure_context(document)
    bad = replace(linked, page_count=2, blocks=tuple(
        replace(b, info=replace(b.info, regions=(SourceRegion(2, b.info.regions[0].bbox),)))
        if b.info.block_id == "a_title" else b for b in linked.blocks))
    with pytest.raises(DocumentValidationError, match="同页"):
        bad.validate()


def test_explicit_figure_marker_can_link_a_body_label_with_large_blank_gap(tmp_path):
    _,_,document=fixture(tmp_path)
    title=TextBlock(BlockInfo("marked","report",(SourceRegion(1,(.10,.21,.40,.235)),),role="body"),"图：发电量（TWh）")
    blocks=tuple(b for b in document.blocks if b.info.block_id!="a_title")
    linked=figures(associate_figure_context(replace(document,blocks=(*blocks,title))))
    assert linked["a"].context.title_ids==("marked",)
    assert "marked" not in linked["b"].context.title_ids


@pytest.mark.asyncio
async def test_compound_caption_splits_only_when_original_pdf_chars_verify_each_part(tmp_path):
    import fitz
    path=tmp_path/"captions.pdf"
    with fitz.open() as pdf:
        page=pdf.new_page(width=800,height=600)
        page.insert_text((40,160),"图：甲指标（吨）",fontname="china-s",fontsize=10)
        page.insert_text((440,160),"图：乙指标（万元）",fontname="china-s",fontsize=10)
        asset_bytes=page.get_pixmap().tobytes("png")
        pdf.save(path)
    store=JsonDocumentStore(tmp_path/"evidence")
    image=store.save_asset(asset_bytes,media_type="image/png")
    original=TextBlock(BlockInfo("merged","report",(SourceRegion(1,(.04,.24,.88,.28)),),role="caption"),
                       "图：甲指标（吨） 图：乙指标（万元）")
    left=FigureBlock(BlockInfo("left","report",(SourceRegion(1,(.05,.35,.45,.70)),)),image,
                     context=RelatedContext(title_ids=("merged",)))
    right=FigureBlock(BlockInfo("right","report",(SourceRegion(1,(.52,.35,.95,.70)),)),image)
    doc=ParsedDocument("report","captions.pdf","fake",(original,left,right),page_count=1,
                       source_pdf=store.reference_source_pdf(path))
    complete=await enrich_figure_context(doc,store)
    by_id={b.info.block_id:b for b in complete.blocks}
    fs=figures(complete)
    assert by_id["merged"].text==original.text
    assert [by_id[i].text for i in fs["left"].context.title_ids]==["图：甲指标（吨）"]
    assert [by_id[i].text for i in fs["right"].context.title_ids]==["图：乙指标（万元）"]
    assert fs["left"].context_view is not None and fs["right"].context_view is not None
    # OCR文字与原PDF不一致时，不制造片段坐标。
    bad=replace(doc,blocks=(replace(original,text="图：甲指标（吨） 图：不存在的标题"),left,right))
    unresolved=await enrich_figure_context(bad,store)
    assert all("::caption_" not in b.info.block_id for b in unresolved.blocks)
