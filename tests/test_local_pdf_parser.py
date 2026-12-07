"""Local结构化入口与实际PDF阅读顺序回归。"""
from __future__ import annotations

import threading

import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import JsonDocumentStore
from knowledge.ingestion.infrastructure.parsing import local_pdf
from knowledge.ingestion.infrastructure.parsing.local_document import _detect_and_sort_columns
from knowledge.ingestion.infrastructure.parsing.local_pdf import LocalPdfParserAdapter


@pytest.mark.asyncio
async def test_local_adapter_normalizes_request_and_extracts_off_event_loop(tmp_path, monkeypatch):
    event_thread = threading.get_ident()
    captured = {}
    expected = object()

    def extract(request, store, *, precheck_tables):
        captured.update(request=request, store=store, precheck=precheck_tables,
                        thread=threading.get_ident())
        return expected

    monkeypatch.setattr(local_pdf, "load_structured_document", extract)
    store = JsonDocumentStore(tmp_path)
    result = await LocalPdfParserAdapter().parse_document(
        ParseRequest(" report.pdf "), store=store, precheck_tables=True,
    )
    assert result is expected
    assert captured["request"].file_path == "report.pdf"
    assert captured["store"] is store and captured["precheck"] is True
    assert captured["thread"] != event_thread


@pytest.mark.asyncio
async def test_local_adapter_rejects_empty_request_before_extraction(tmp_path):
    with pytest.raises(ValueError, match="路径不能为空"):
        await LocalPdfParserAdapter().parse_document(
            ParseRequest(" "), store=JsonDocumentStore(tmp_path),
        )

def test_columns_and_spanning_table_keep_reading_order() -> None:
    def block(text, bbox):
        return {"text": text, "bbox": bbox}

    elements = [
        block("right-bottom", (65, 70, 95, 80)),
        block("left-top", (5, 10, 35, 20)),
        block("spanning-table", (5, 40, 95, 60)),
        block("right-top", (65, 10, 95, 20)),
        block("left-bottom", (5, 70, 35, 80)),
    ]
    assert [b["text"] for b in _detect_and_sort_columns(elements, 100)] == [
        "left-top", "right-top", "spanning-table", "left-bottom", "right-bottom",
    ]
    # 单栏表格与左右栏元素都进入排序，而非提前添加表格。
    assert [b["text"] for b in _detect_and_sort_columns([
        block("left-after", (5, 40, 35, 50)),
        block("right", (65, 10, 95, 20)),
        block("left-table", (5, 25, 35, 35)),
        block("left-before", (5, 10, 35, 20)),
    ], 100)] == ["left-before", "left-table", "left-after", "right"]


def test_overlapping_spanning_element_marks_order_unreliable() -> None:
    blocks = _detect_and_sort_columns([
        {"text": "left", "bbox": (5, 20, 35, 60)},
        {"text": "right", "bbox": (65, 20, 95, 60)},
        {"text": "wide", "bbox": (5, 40, 95, 70)},
    ], 100)
    assert len(blocks) == 3
    assert all(b["reading_order_reliable"] is False for b in blocks)


@pytest.mark.asyncio
async def test_real_local_pdf_preserves_table_barrier_and_cross_page_neighbors(tmp_path) -> None:
    import fitz

    from knowledge.ingestion.document_processing import DocumentProcessor, JsonDocumentStore, to_parse_result

    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((60, 100), "Before the table.")
        for x in (60, 200, 340):
            page.draw_line((x, 180), (x, 280))
        for y in (180, 230, 280):
            page.draw_line((60, y), (340, y))
        page.insert_text((70, 210), "Metric")
        page.insert_text((210, 210), "Value")
        page.insert_text((70, 260), "Revenue")
        page.insert_text((210, 260), "100")
        page.insert_text((60, 350), "After the table.")
        page = pdf.new_page(width=600, height=800)
        page.insert_text((60, 100), "Continued on page two.")
        pdf.save(path)
    document = await LocalPdfParserAdapter().parse_document(
        ParseRequest(file_path=str(path)), store=JsonDocumentStore(tmp_path / "evidence")
    )
    parsed = to_parse_result(DocumentProcessor(count_tokens=len).process(document))
    assert [c.doc_type for c in parsed.chunks] == ["text", "table", "table", "text", "text"]
    before, overview, table, after, continued = parsed.chunks
    assert overview.metadata["entry_role"] == "table_overview"
    assert table.metadata["entry_role"] == "table_rows"
    assert "Before the table." in before.content
    assert "After the table." in after.content
    assert "next_chunk_id" not in before.metadata
    assert "previous_chunk_id" not in after.metadata
    assert after.metadata["next_chunk_id"] == continued.chunk_id
    assert continued.metadata["previous_chunk_id"] == after.chunk_id
    assert table.source_pages == (1,)
