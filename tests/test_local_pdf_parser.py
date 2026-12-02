from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.infrastructure.parsing import local_pdf
from knowledge.ingestion.infrastructure.parsing.local_pdf import (
    LocalPdfParserAdapter,
)


def test_local_pdf_splitter_uses_embedding_tokenizer(monkeypatch) -> None:
    tokenizer = object()
    captured: dict[str, Any] = {}
    expected_splitter = object()

    monkeypatch.setattr(local_pdf, "_load_chunk_tokenizer", lambda _name: tokenizer)

    def fake_factory(received_tokenizer: object, **kwargs: Any) -> object:
        captured["tokenizer"] = received_tokenizer
        captured.update(kwargs)
        return expected_splitter

    monkeypatch.setattr(
        local_pdf.RecursiveCharacterTextSplitter,
        "from_huggingface_tokenizer",
        staticmethod(fake_factory),
    )

    splitter, loaded_tokenizer = local_pdf._create_text_splitter(
        tokenizer_name="BAAI/bge-small-zh-v1.5",
        chunk_size=448,
        chunk_overlap=48,
    )

    assert splitter is expected_splitter
    assert loaded_tokenizer is tokenizer
    assert captured["tokenizer"] is tokenizer
    assert captured["chunk_size"] == 448
    assert captured["chunk_overlap"] == 48
    assert captured["separators"][:2] == ["\n\n", "\n"]


def test_local_pdf_adapter_forwards_shared_pdf_chunking_policy(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_loader(file_path: str, **kwargs: Any) -> list[object]:
        captured["file_path"] = file_path
        captured.update(kwargs)
        return []

    monkeypatch.setattr(local_pdf, "load_pdf_with_layout", fake_loader)
    adapter = LocalPdfParserAdapter(
        chunking_max_tokens=448,
        chunking_overlap_tokens=48,
        chunking_tokenizer="BAAI/bge-small-zh-v1.5",
    )

    result = adapter._parse_sync(ParseRequest(file_path="report.pdf"))

    assert result.parser_name == "local"
    assert captured == {
        "file_path": "report.pdf",
        "source_root": None,
        "chunk_size": 448,
        "chunk_overlap": 48,
        "tokenizer_name": "BAAI/bge-small-zh-v1.5",
    }


def test_local_pdf_adapter_rejects_invalid_token_budget() -> None:
    for kwargs in (
        {"chunking_max_tokens": 63},
        {"chunking_max_tokens": 448, "chunking_overlap_tokens": 448},
        {"chunking_tokenizer": " "},
    ):
        try:
            LocalPdfParserAdapter(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("无效的本地 PDF Token 分块配置应被拒绝")


def test_local_pdf_splitter_rejects_budget_at_model_hard_limit(monkeypatch) -> None:
    class Tokenizer:
        model_max_length = 512

    monkeypatch.setattr(local_pdf, "_load_chunk_tokenizer", lambda _name: Tokenizer())

    try:
        local_pdf._create_text_splitter(
            tokenizer_name="BAAI/bge-small-zh-v1.5",
            chunk_size=512,
            chunk_overlap=48,
        )
    except ValueError as exc:
        assert "预留空间" in str(exc)
    else:
        raise AssertionError("本地 PDF 分块不得顶满 Embedding 模型硬上限")


class _Splitter:
    def split_text(self, text):
        return [text]


class _Tokenizer:
    model_max_length = 512

    def encode(self, text, **kwargs):
        return list(text)


def test_table_separates_text_runs_and_chunk_indices() -> None:
    table = Document(page_content="| A |", metadata={"chunk_id": "t", "doc_type": "table"})
    elements = [
        {"text": "上方正文", "bbox": (10, 10, 90, 20)},
        {"text": "表格", "bbox": (10, 30, 90, 50), "document": table},
        {"text": "下方正文", "bbox": (10, 60, 90, 70)},
    ]
    documents = local_pdf._chunk_page_elements(
        elements, splitter=_Splitter(), tokenizer=_Tokenizer(), filename="a.pdf",
        file_path="a.pdf", page=1, industry=None,
    )
    assert [d.page_content for d in documents] == ["上方正文", "| A |", "下方正文"]
    assert [d.metadata["chunk_id"] for d in documents] == [
        "a.pdf::page_1::chunk_0", "t", "a.pdf::page_1::chunk_1",
    ]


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
    assert [b["text"] for b in local_pdf._detect_and_sort_columns(elements, 100)] == [
        "left-top", "right-top", "spanning-table", "left-bottom", "right-bottom",
    ]
    # 单栏表格与左右栏元素都进入排序，而非提前添加表格。
    assert [b["text"] for b in local_pdf._detect_and_sort_columns([
        block("left-after", (5, 40, 35, 50)),
        block("right", (65, 10, 95, 20)),
        block("left-table", (5, 25, 35, 35)),
        block("left-before", (5, 10, 35, 20)),
    ], 100)] == ["left-before", "left-table", "left-after", "right"]


def test_overlapping_spanning_element_marks_order_unreliable() -> None:
    blocks = local_pdf._detect_and_sort_columns([
        {"text": "left", "bbox": (5, 20, 35, 60)},
        {"text": "right", "bbox": (65, 20, 95, 60)},
        {"text": "wide", "bbox": (5, 40, 95, 70)},
    ], 100)
    assert len(blocks) == 3
    assert all(b["reading_order_reliable"] is False for b in blocks)


def test_real_local_pdf_preserves_table_barrier_and_cross_page_neighbors(tmp_path, monkeypatch) -> None:
    import fitz

    from knowledge.ingestion.parsing import annotate_pdf_adjacency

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
    monkeypatch.setattr(local_pdf, "_create_text_splitter", lambda **kwargs: (_Splitter(), _Tokenizer()))
    parsed = annotate_pdf_adjacency(LocalPdfParserAdapter()._parse_sync(ParseRequest(file_path=str(path))))
    assert [c.doc_type for c in parsed.chunks] == ["text", "table", "text", "text"]
    before, table, after, continued = parsed.chunks
    assert "Before the table." in before.content
    assert "After the table." in after.content
    assert "next_chunk_id" not in before.metadata
    assert "previous_chunk_id" not in after.metadata
    assert after.metadata["next_chunk_id"] == continued.chunk_id
    assert continued.metadata["previous_chunk_id"] == after.chunk_id
    assert table.source_pages == (1,)
