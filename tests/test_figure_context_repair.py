"""图内标题、偏移题注及错误原生关系的回归。"""

from knowledge.ingestion.document_processing import (
    BlockInfo, FigureBlock, ParsedDocument, RelatedContext, SourceRegion, TextBlock,
)
from knowledge.ingestion.document_processing.figure_context import associate_figure_context, repair_figure_context


def text(identifier, value, box, role="heading"):
    return TextBlock(BlockInfo(identifier, "doc", (SourceRegion(1, box),), role=role), value)


def figure(identifier, box, titles=()):
    return FigureBlock(BlockInfo(identifier, "doc", (SourceRegion(1, box),)),
                       context=RelatedContext(title_ids=titles))


def document(*blocks):
    return ParsedDocument("doc", "report.pdf", "fake", blocks, page_count=1)


def test_internal_heading_is_recovered_without_model_and_source_is_not_title():
    doc = document(text("title", "各收入区间企业数量占比", (.44, .53, .68, .55)),
                   text("source", "资料来源：研究机构", (.44, .81, .70, .83), "caption"),
                   figure("chart", (.43, .51, .76, .77), ("source",)))
    linked = associate_figure_context(doc)
    chart = linked.blocks[-1]
    assert chart.context.title_ids == ("title",)
    assert "source" in chart.context.text_ids
    assert next(link for link in chart.context_links if link.text_id == "source").relation == "source"
    assert associate_figure_context(linked) == linked


def test_explicit_offset_caption_attaches_but_same_geometry_generic_heading_abstains():
    from dataclasses import replace

    doc = document(text("title", "图：海外云计算市场格局", (.52, .23, .68, .25)),
                   figure("chart", (.58, .32, .83, .70)))
    assert associate_figure_context(doc).blocks[-1].context.title_ids == ("title",)
    changed = replace(doc, blocks=(replace(doc.blocks[0], text="共享业务章节"), doc.blocks[1]))
    assert associate_figure_context(changed).blocks[-1].context.title_ids == ()


def test_caption_misassigned_to_margin_logo_is_released_to_unique_chart():
    doc = document(text("title", "图：海外零售市场份额", (.74, .11, .94, .13), "caption"),
                   figure("logo", (.79, .04, .95, .10), ("title",)),
                   figure("chart", (.78, .16, .96, .48)))
    linked = associate_figure_context(doc)
    assert linked.blocks[1].context.title_ids == ()
    assert linked.blocks[2].context.title_ids == ("title",)
    assert any("caption_released:title" in i for i in linked.blocks[1].info.issues)
    assert associate_figure_context(linked) == linked


def test_small_business_picture_native_caption_kept_without_unique_replacement():
    doc = document(text("title", "图：品牌标识设计案例", (.74, .11, .94, .13), "caption"),
                   figure("picture", (.79, .04, .95, .10), ("title",)))
    assert repair_figure_context(doc).blocks[-1].context.title_ids == ("title",)


def test_excluded_target_cannot_take_a_small_picture_caption():
    from dataclasses import replace

    target = figure("quarantined", (.78, .16, .96, .48))
    target = replace(target, info=replace(target.info, quality_state="excluded"))
    doc = document(text("title", "图：海外零售市场份额", (.74, .11, .94, .13), "caption"),
                   figure("picture", (.79, .04, .95, .10), ("title",)), target)
    assert repair_figure_context(doc).blocks[1].context.title_ids == ("title",)


def test_body_text_and_interior_axis_labels_are_not_promoted_to_titles():
    doc = document(text("body", "正文说明销售结构", (.44, .52, .68, .54), "body"),
                   text("axis", "销量", (.44, .64, .48, .67)),
                   figure("chart", (.43, .51, .76, .77)))
    assert associate_figure_context(doc).blocks[-1].context.title_ids == ()
