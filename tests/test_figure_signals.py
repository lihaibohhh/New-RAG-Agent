"""原生对象线索无需渲染；重复标识与业务图的保护边界。"""

from dataclasses import replace

import fitz

from knowledge.ingestion.document_processing import (
    BlockInfo, FigureBlock, JsonDocumentStore, OcrSpan, ParsedDocument, SourceRegion, TextBlock,
)
from knowledge.ingestion.document_processing.figure_policy import figure_decisions
from knowledge.ingestion.infrastructure.parsing.figure_signals import annotate_pdf_figure_signals


def info(identifier, page, box):
    return BlockInfo(identifier, "doc", (SourceRegion(page, box),), role="body")


def test_repeated_raster_margin_is_detected_with_empty_ocr(tmp_path, monkeypatch):
    import io
    from PIL import Image

    raw = io.BytesIO()
    Image.new("RGB", (40, 40), "blue").save(raw, format="PNG")
    store = JsonDocumentStore(tmp_path / "evidence", defer_images=True)
    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        for _ in range(3):
            page = pdf.new_page(width=600, height=800)
            page.insert_image(fitz.Rect(30, 730, 90, 790), stream=raw.getvalue())
        pdf.save(path)
    store.reference_source_pdf(path)
    box = (.05, .9125, .15, .9875)
    figures = tuple(FigureBlock(info(f"f{p}", p, box), store.reference_crop(str(path), p, box)) for p in (1, 2, 3))
    doc = ParsedDocument("doc", "report.pdf", "fake", figures, page_count=3)
    def forbidden(*args, **kwargs):
        raise AssertionError("native signals must not render")
    monkeypatch.setattr(fitz.Page, "get_pixmap", forbidden)
    with fitz.open(path) as pdf:
        marked = annotate_pdf_figure_signals(doc, pdf)
    assert all(d.reason == "repeated_pdf_image" for d in figure_decisions(marked))
    # 有数据单位的重复图不能仅因原生对象重复就当作标识删除。
    metrics = replace(marked, blocks=tuple(replace(b, ocr_spans=(OcrSpan("收入占比 20%"),)) for b in marked.blocks))
    assert not any(d.action == "noise" for d in figure_decisions(metrics))
    assert not list(store.root.rglob("*.png"))


def test_single_filled_small_path_is_noise_but_business_text_protects_it():
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.draw_circle((300, 400), 15, fill=(0, 0, 1), color=None)
        box = (.475, .48125, .525, .51875)
        doc = ParsedDocument("doc", "report.pdf", "fake", (FigureBlock(info("circle", 1, box)),), page_count=1)
        marked = annotate_pdf_figure_signals(doc, pdf)
        assert figure_decisions(marked)[0].reason == "isolated_vector_decoration"
        label = TextBlock(info("label", 1, box), "处理节点")
        protected = annotate_pdf_figure_signals(replace(doc, blocks=(*doc.blocks, label)), pdf)
        assert not any(d.action == "noise" for d in figure_decisions(protected))


def test_unlabelled_large_circle_and_numeric_chart_are_not_removed():
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.draw_circle((300, 400), 140, fill=(0, 0, 1), color=None)
        box = (.25, .30, .75, .70)
        figure = FigureBlock(info("chart", 1, box), ocr_spans=(OcrSpan("业务收入 100万元"),))
        doc = ParsedDocument("doc", "report.pdf", "fake", (figure,), page_count=1)
        marked = annotate_pdf_figure_signals(doc, pdf)
        assert not any(d.action == "noise" for d in figure_decisions(marked))


def test_isolated_rectangle_may_be_statistical_bar_and_is_not_suppressed():
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.draw_rect(fitz.Rect(280, 380, 300, 440), fill=(0, 0, 1))
        box = (280/600, 380/800, .5, .55)
        doc = ParsedDocument("doc", "report.pdf", "fake", (FigureBlock(info("bar", 1, box)),), page_count=1)
        marked = annotate_pdf_figure_signals(doc, pdf)
        assert not any(d.action == "noise" for d in figure_decisions(marked))


def test_complex_repeated_small_vector_needs_three_distinct_pages():
    with fitz.open() as pdf:
        blocks = []
        for number in (1, 2, 3):
            page = pdf.new_page(width=600, height=800)
            points = [fitz.Point(250 + i*2, 400 + (i % 2)*12) for i in range(16)]
            page.draw_polyline(points, fill=(0, 0, 1), color=None, closePath=True)
            blocks.append(FigureBlock(info(f"symbol{number}", number, (250/600, .5, 280/600, 412/800))))
        doc = ParsedDocument("doc", "report.pdf", "fake", tuple(blocks), page_count=3)
        marked = annotate_pdf_figure_signals(doc, pdf)
        assert all(d.reason == "repeated_vector_decoration" for d in figure_decisions(marked))
        assert not any(d.action == "noise" for d in figure_decisions(replace(marked, blocks=marked.blocks[:2])))
