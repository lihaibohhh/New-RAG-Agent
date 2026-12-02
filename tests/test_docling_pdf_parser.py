from __future__ import annotations

import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.infrastructure.parsing.docling_pdf import (
    DoclingServiceAdapter, DoclingParserError, _PdfSegment,
)
from knowledge.ingestion.parsing import annotate_pdf_adjacency


def _table_chunk(
    *,
    index: int,
    text: str,
    table_ref: str = "#/tables/0",
    page: int = 1,
    tokens: int = 20,
) -> dict[str, object]:
    return {
        "chunk_index": index,
        "text": text,
        "page_numbers": [page],
        "doc_items": [table_ref],
        "num_tokens": tokens,
    }


def test_docling_request_configures_hybrid_chunker() -> None:
    adapter = DoclingServiceAdapter(
        base_url="http://docling.test",
        chunking_max_tokens=320,
        chunking_tokenizer="test-tokenizer",
        chunking_merge_peers=False,
    )

    assert adapter._chunking_form_fields() == {
        "chunking_max_tokens": "320",
        "chunking_tokenizer": "test-tokenizer",
        "chunking_merge_peers": "false",
        "chunking_use_markdown_tables": "true",
        "chunking_include_raw_text": "true",
    }


def test_docling_recombines_fragments_from_the_same_table() -> None:
    request = ParseRequest(file_path="report.pdf")
    payload = {
        "chunks": [
            _table_chunk(
                index=0,
                text="| 指标 | 金额 |\n| --- | --- |\n| 收入 | 100 |",
                page=1,
                tokens=30,
            ),
            _table_chunk(
                index=1,
                text="| 指标 | 金额 |\n| --- | --- |\n| 利润 | 20 |",
                table_ref="/tables/0",
                page=2,
                tokens=25,
            ),
        ]
    }

    result = DoclingServiceAdapter._normalize_result(request, payload)

    assert len(result.chunks) == 1
    chunk = result.chunks[0]
    assert chunk.doc_type == "table"
    assert chunk.source_pages == (1, 2)
    assert "| 收入 | 100 |" in chunk.content
    assert "| 利润 | 20 |" in chunk.content
    assert chunk.content.count("| 指标 | 金额 |") == 2
    assert chunk.metadata["num_tokens"] == 55
    assert chunk.metadata["docling_table_fragment_count"] == 2
    assert chunk.metadata["docling_table_preserved"] is True


def test_docling_keeps_different_tables_and_text_separate() -> None:
    request = ParseRequest(file_path="report.pdf")
    payload = {
        "chunks": [
            _table_chunk(index=0, text="| A |\n| --- |", table_ref="#/tables/0"),
            {
                "chunk_index": 1,
                "text": "普通正文",
                "page_numbers": [1],
                "doc_items": ["#/texts/0"],
                "num_tokens": 4,
            },
            _table_chunk(index=2, text="| B |\n| --- |", table_ref="#/tables/1"),
        ]
    }

    result = DoclingServiceAdapter._normalize_result(request, payload)

    assert [chunk.doc_type for chunk in result.chunks] == ["table", "text", "table"]


def test_docling_can_leave_table_fragments_split() -> None:
    request = ParseRequest(file_path="report.pdf")
    payload = {
        "chunks": [
            _table_chunk(index=0, text="| A |\n| --- |"),
            _table_chunk(index=1, text="| B |\n| --- |"),
        ]
    }

    result = DoclingServiceAdapter._normalize_result(
        request,
        payload,
        preserve_tables=False,
    )

    assert len(result.chunks) == 2


def test_docling_rejects_chunk_limits_outside_supported_range() -> None:
    for value in (63, 8_193):
        try:
            DoclingServiceAdapter(
                base_url="http://docling.test",
                chunking_max_tokens=value,
            )
        except ValueError as exc:
            assert "64 到 8192" in str(exc)
        else:
            raise AssertionError("无效的 chunking_max_tokens 应被拒绝")


def _text(index: int, page: int = 1) -> dict:
    return {"chunk_index": index, "text": f"text-{index}", "page_numbers": [page]}


def test_docling_orders_explicit_indices_before_adjacency() -> None:
    parsed = annotate_pdf_adjacency(DoclingServiceAdapter._normalize_result(
        ParseRequest(file_path="report.pdf"),
        {"chunks": [_text(2, 2), _text(0), _text(1)]},
    ))
    assert [c.content for c in parsed.chunks] == ["text-0", "text-1", "text-2"]
    assert parsed.chunks[1].metadata["next_chunk_id"] == parsed.chunks[2].chunk_id


def test_docling_never_merges_table_fragments_across_text() -> None:
    parsed = annotate_pdf_adjacency(DoclingServiceAdapter._normalize_result(
        ParseRequest(file_path="report.pdf"), {"chunks": [
            _table_chunk(index=0, text="| First |"), _text(1),
            _table_chunk(index=2, text="| Second |"), _text(3), _text(4),
        ]},
    ))
    assert [c.doc_type for c in parsed.chunks] == ["table", "text", "table", "text", "text"]
    assert "next_chunk_id" not in parsed.chunks[1].metadata
    assert "previous_chunk_id" not in parsed.chunks[3].metadata
    assert parsed.chunks[3].metadata["next_chunk_id"] == parsed.chunks[4].chunk_id


@pytest.mark.parametrize("items", [[_text(0), _text(0)], [_text(-1)], [_text(True)], [_text(1.5)]])
def test_docling_rejects_invalid_or_duplicate_indices(items) -> None:
    with pytest.raises(DoclingParserError):
        DoclingServiceAdapter._normalize_result(ParseRequest(file_path="report.pdf"), {"chunks": items})


def test_docling_missing_indices_or_gaps_do_not_create_false_neighbors() -> None:
    for items in ([{"text": "a", "page_numbers": [1]}, {"text": "b", "page_numbers": [1]}],
                  [_text(0), _text(2)]):
        parsed = annotate_pdf_adjacency(DoclingServiceAdapter._normalize_result(
            ParseRequest(file_path="report.pdf"), {"chunks": items},
        ))
        assert "next_chunk_id" not in parsed.chunks[0].metadata


def test_docling_picture_is_a_nontext_barrier() -> None:
    picture = {**_text(1), "doc_items": ["#/pictures/0"]}
    parsed = annotate_pdf_adjacency(DoclingServiceAdapter._normalize_result(
        ParseRequest(file_path="report.pdf"), {"chunks": [_text(0), picture, _text(2)]},
    ))
    assert parsed.chunks[1].doc_type == "image"
    assert "next_chunk_id" not in parsed.chunks[0].metadata
    assert "previous_chunk_id" not in parsed.chunks[2].metadata


def test_docling_segment_boundary_connects_after_table_merging(tmp_path) -> None:
    request = ParseRequest(file_path="report.pdf")
    first = DoclingServiceAdapter._normalize_result(request, {"chunks": [
        _table_chunk(index=0, text="| A |"), _table_chunk(index=1, text="| B |"), _text(2, 3),
    ]}, segment=_PdfSegment(tmp_path / "s1.pdf", 1, 1, 3))
    second = DoclingServiceAdapter._normalize_result(request, {"chunks": [_text(0)]},
        segment=_PdfSegment(tmp_path / "s2.pdf", 2, 4, 6), page_offset=3)
    parsed = annotate_pdf_adjacency(DoclingServiceAdapter._merge_segment_results(request, [first, second]))
    assert len(parsed.chunks) == 3
    assert parsed.chunks[1].metadata["next_chunk_id"] == parsed.chunks[2].chunk_id
    assert parsed.chunks[2].source_page == 4
