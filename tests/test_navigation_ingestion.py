"""共享目录规则、解析前拦截及零检索单元的建库闭环。"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from knowledge.ingestion.contracts import ParseRequest, ParseResult
from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentProcessor, JsonDocumentStore, ParsedDocument, RelatedContext,
    SourceRegion, TableBlock, TableCell, TextBlock,
)
from knowledge.ingestion.document_processing.navigation import (
    NavigationLine, annotate_navigation, classify_navigation, navigation_only,
)
from knowledge.ingestion.infrastructure.parsing.docling_document import adapt_docling_document
from knowledge.ingestion.infrastructure.parsing.local_pdf import LocalPdfParserAdapter
from knowledge.ingestion.infrastructure.storage import JsonIngestionManifestAdapter
from knowledge.ingestion.parsing import DocumentParsingService
from knowledge.ingestion.pdf_routing import PdfParserRouter, PdfProfile
from knowledge.ingestion.service import IngestionPipeline
from knowledge.settings import IngestionBatchSettings


ENTRIES = ("1、整体总市场", "2、细分总市场", "3、出口市场", "4、厂商表现")
ENGLISH = ("1. Market overview", "2. Financial analysis", "3. Industry outlook")


def decision(*texts):
    return classify_navigation(tuple(NavigationLine(t) for t in texts))


@pytest.mark.parametrize("heading,entries", [
    ("目录", ENTRIES), ("目录 Contents", ENTRIES), ("目次", ENTRIES),
    ("Table of contents", ENGLISH), ("Contents", ("Overview .... 1", "Analysis .... 3", "Outlook .... 8")),
    ("图表目录", ("图1 市场份额", "图2 资产变化", "表1 财务指标")),
    ("目录", ("1.1 SPD定义及要素介绍", "1.2 SPD行业发展历史", "1.3 SPD管理模式价值")),
])
def test_shared_rule_does_not_require_page_numbers(heading, entries):
    result = decision(heading, *entries)
    assert result.confirmed and result.entry_count == len(entries)


@pytest.mark.parametrize("texts", [
    ("目录",), ("目录", "1、说明", "2、市场"),
    ("目录", "1、说明", "1、说明", "1、说明"),
    ("附录", "1、主体甲 100 200 300", "2、主体乙 200 300 400", "3、主体丙 300 400 500"),
    ("投资目录的变化影响资本开支", *ENTRIES),
    ("目录", "1、主体甲 100 200 300", "2、主体乙 200 300 400", "3、主体丙 300 400 500"),
    ENTRIES,  # 未标标题的续页不自动继承。
])
def test_weak_or_financial_content_is_not_navigation(texts):
    assert not decision(*texts).confirmed


def test_bottom_heading_does_not_confirm_whole_page():
    lines = (NavigationLine("目录", (0, .8, 1, .9)), *(NavigationLine(t) for t in ENTRIES))
    assert not classify_navigation(lines).confirmed


def test_source_coordinates_override_flattened_table_coordinates():
    table = TableBlock(info("table"), 1, 1, (TableCell(0, 1, 0, 1, "\n".join(("目录", *ENTRIES))),))
    document = ParsedDocument("document", "report.pdf", "fake", (table,), page_count=1)
    source = (NavigationLine("目录", (0, .8, 1, .9)), *(NavigationLine(t) for t in ENTRIES))
    assert annotate_navigation(document, {1: source}) == document


def test_empty_source_text_allows_native_ocr_navigation_fallback():
    table = TableBlock(info("table"), 1, 1, (TableCell(0, 1, 0, 1, "\n".join(("目录", *ENTRIES))),))
    document = ParsedDocument("document", "report.pdf", "fake", (table,), page_count=1)
    assert navigation_only(annotate_navigation(document, {1: ()}))


def info(name, page=1, role="body"):
    return BlockInfo(name, "document", (SourceRegion(page, (0, .1, 1, .9)),), role=role)


@pytest.mark.parametrize("table_shaped", [True, False])
def test_same_rule_handles_native_table_or_text_and_preserves_raw_data(table_shaped):
    text = "\n".join(("目录", *ENTRIES))
    if table_shaped:
        blocks = (TableBlock(info("toc"), 1, 1, (TableCell(0, 1, 0, 1, text),)),)
    else:
        blocks = tuple(TextBlock(info(str(i)), t) for i, t in enumerate(text.splitlines()))
    original = ParsedDocument("document", "report.pdf", "fake", blocks, page_count=1)
    annotated = annotate_navigation(original)
    assert all(b.info.role == "toc" for b in annotated.blocks)
    assert original.blocks[0].info.role == "body"
    assert navigation_only(annotated)
    assert annotate_navigation(annotated) == annotated
    processed = DocumentProcessor(count_tokens=forbidden).process(annotated)
    assert not processed.units
    assert processed.document.blocks == annotated.blocks


def forbidden(*args, **kwargs):
    raise AssertionError("navigation must not initialize index, tokenize, or call Docling")


def test_native_block_label_does_not_hide_other_page_content_or_unseen_pages():
    original = ParsedDocument("document", "report.pdf", "fake", (
        TextBlock(info("native", role="toc"), "native navigation"),
        TextBlock(info("body"), "Financial facts"),
    ), page_count=1)
    assert annotate_navigation(original) == original
    assert not navigation_only(original)
    assert not navigation_only(replace(original, blocks=original.blocks[:1], page_count=2))


def test_multiregion_table_with_one_factual_page_is_not_excluded():
    table = TableBlock(replace(info("table"), regions=(SourceRegion(1), SourceRegion(2))),
                       1, 1, (TableCell(0, 1, 0, 1, "Financial facts"),))
    document = ParsedDocument("document", "report.pdf", "fake", (table,), page_count=2)
    result = annotate_navigation(document, {1: tuple(NavigationLine(t) for t in ("目录", *ENTRIES))})
    assert result.blocks[0].info.role == "body"


def test_navigation_is_not_reintroduced_through_table_context():
    navigation = TextBlock(info("toc", role="toc"), "目录秘密文字")
    table = TableBlock(info("table", 2), 2, 1, (
        TableCell(0, 1, 0, 1, "Assets", column_header=True),
        TableCell(1, 2, 0, 1, "100", column_header=False),
    ), context=RelatedContext(title_ids=("toc",)))
    result = DocumentProcessor(count_tokens=len).process(
        ParsedDocument("document", "report.pdf", "fake", (navigation, table), page_count=2)
    )
    assert result.units
    assert all("目录秘密文字" not in u.content and not u.context.title_ids for u in result.units)
    assert result.document.blocks[1].context.title_ids == ("toc",)


@pytest.fixture
def toc_pdf(tmp_path):
    import fitz

    source_dir = tmp_path / "input"
    source_dir.mkdir()
    path = source_dir / "contents.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        for i, text in enumerate(("Contents", *ENGLISH)):
            page.insert_text((60, 90 + i * 40), text)
        pdf.save(path)
    return path


def parser_service(store, *, pages=1, counter=forbidden):
    route = PdfParserRouter(
        local_parser=LocalPdfParserAdapter(),
        docling_parser=SimpleNamespace(parse_document=forbidden), docling_enabled=True,
        mode="local", profile_provider=lambda *_: PdfProfile(pages, 0, 500),
    )
    return DocumentParsingService(pdf_parser=route, other_parser=None, document_store=store,
                                  processor=DocumentProcessor(count_tokens=counter))


@pytest.mark.asyncio
async def test_local_skips_table_detection_and_pure_toc_passes_as_intentional_skip(toc_pdf, tmp_path, monkeypatch):
    import pdfplumber

    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", forbidden)
    store = JsonDocumentStore(tmp_path / "evidence")
    result = await parser_service(store).parse(ParseRequest(str(toc_pdf)))
    assert result.skip_reason == "navigation_only" and not result.chunks
    assert result.parser_name == "local"
    from knowledge.ingestion.infrastructure.parsing.document_support import document_id

    document = store.load(document_id(str(toc_pdf)))
    assert len(document.blocks) == 1 and isinstance(document.blocks[0], TextBlock)
    assert document.blocks[0].info.role == "toc"
    assert store.load_quality_audit(document.document_id)["status"] == "skipped"


@pytest.mark.asyncio
async def test_mixed_document_keeps_body_order_and_original_page(toc_pdf, tmp_path, monkeypatch):
    import fitz
    import pdfplumber

    with fitz.open(toc_pdf) as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((60, 150), "Financial business outlook and revenue. " * 4, fontsize=6)
        pdf.saveIncr()
    original = pdfplumber.page.Page.find_tables
    seen = []

    def find_tables(page, *args, **kwargs):
        seen.append(page.page_number)
        assert page.page_number != 1
        return original(page, *args, **kwargs)

    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", find_tables)
    result = await parser_service(JsonDocumentStore(tmp_path / "evidence"), pages=2, counter=len).parse(
        ParseRequest(str(toc_pdf))
    )
    assert seen == [2] and result.chunks and result.skip_reason is None
    assert all(c.source_page == 2 and "Market overview" not in c.content for c in result.chunks)


def test_docling_uses_shared_source_rule_even_if_native_result_is_a_table(toc_pdf, tmp_path, monkeypatch):
    import knowledge.ingestion.infrastructure.parsing.docling_document as adapter

    monkeypatch.setattr(adapter, "crop_preview", forbidden)
    native = {
        "schema_name": "DoclingDocument", "pages": {"1": {"size": {"width": 600, "height": 800}}},
        "texts": [], "pictures": [],
        "body": {"children": [{"$ref": "#/tables/0"}]},
        "tables": [{"self_ref": "#/tables/0", "label": "table",
                    "prov": [{"page_no": 1, "bbox": {"l": 50, "t": 50, "r": 550, "b": 500,
                                                           "coord_origin": "TOPLEFT"}}],
                    "data": {"num_rows": 1, "num_cols": 1, "table_cells": [{
                        "start_row_offset_idx": 0, "end_row_offset_idx": 1,
                        "start_col_offset_idx": 0, "end_col_offset_idx": 1,
                        "text": "Contents\n" + "\n".join(ENGLISH),
                    }]}}],
    }
    store = JsonDocumentStore(tmp_path / "evidence")
    document = adapt_docling_document(ParseRequest(str(toc_pdf)), {"document": {"json_content": native}}, store=store)
    assert isinstance(document.blocks[0], TableBlock) and document.blocks[0].cells
    assert document.blocks[0].info.role == "toc" and document.blocks[0].asset is None
    assert not DocumentProcessor(count_tokens=forbidden).process(document).units


def test_pipeline_remembers_navigation_skip_without_initializing_writer(toc_pdf, tmp_path, monkeypatch):
    import knowledge.ingestion.service as service

    monkeypatch.setattr(service, "summarize_last_run", lambda: None)
    manifest = JsonIngestionManifestAdapter(tmp_path / "manifest.json")
    pipeline = IngestionPipeline(
        writer=SimpleNamespace(initialize=forbidden, write=forbidden,
                               complete_pending_ingestion=lambda **kwargs: False), manifest=manifest,
        preflight=SimpleNamespace(ensure_ready=lambda: None),
        document_parser=parser_service(JsonDocumentStore(tmp_path / "evidence")),
        index_changed=SimpleNamespace(notify_index_changed=forbidden),
        config=IngestionBatchSettings(workers=1),
    )
    first = pipeline.ingest_sync(str(toc_pdf.parent))
    assert first.status == "completed" and first.chunks_written == 0
    assert first.files_skipped == 1 and first.details["intentionally_skipped"] == 1
    assert str(toc_pdf) in manifest.load()
    second = pipeline.ingest_sync(str(toc_pdf.parent))
    assert second.status == "up_to_date" and second.files_selected == 0


def test_empty_parse_is_not_misreported_or_remembered_as_navigation(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("original input", encoding="utf-8")

    class EmptyParser:
        async def parse(self, request):
            return ParseResult(source_file=path.name, parser_name="fake", chunks=())

    manifest = JsonIngestionManifestAdapter(tmp_path / "manifest.json")
    result = IngestionPipeline(
        writer=SimpleNamespace(initialize=forbidden, write=forbidden), manifest=manifest,
        preflight=SimpleNamespace(ensure_ready=lambda: None), document_parser=EmptyParser(),
        index_changed=SimpleNamespace(notify_index_changed=forbidden),
        config=IngestionBatchSettings(workers=1),
    ).ingest_sync(str(tmp_path))
    assert result.status == "no_content" and result.files_skipped == 0
    assert result.details["intentionally_skipped"] == 0 and manifest.load() == {}
