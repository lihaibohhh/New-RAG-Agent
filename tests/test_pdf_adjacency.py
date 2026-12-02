from __future__ import annotations

from dataclasses import replace

import pytest

from knowledge.ingestion.contracts import ParseRequest, ParseResult, ParsedChunk
from knowledge.ingestion.parsing import (
    DocumentParsingService,
    annotate_pdf_adjacency,
    parse_result_to_documents,
)
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter


def chunk(identifier: str, page: int = 1, kind: str = "text", **metadata) -> ParsedChunk:
    return ParsedChunk(
        content=f"正文 {identifier}", source_file="report.pdf", source_page=page,
        source_pages=(page,), chunk_id=identifier, doc_type=kind, metadata=metadata,
    )


def result(*chunks: ParsedChunk) -> ParseResult:
    return ParseResult(source_file="report.pdf", parser_name="test", chunks=chunks)


def test_neighbors_cross_pages_but_never_skip_tables() -> None:
    original = result(chunk("a"), chunk("b", 2), chunk("t", 2, "table"), chunk("c", 2), chunk("d", 3))
    annotated = annotate_pdf_adjacency(original)
    a, b, table, c, d = [item.metadata for item in annotated.chunks]
    assert a["next_chunk_id"] == "b" and "previous_chunk_id" not in a
    assert b["previous_chunk_id"] == "a" and "next_chunk_id" not in b
    assert "previous_chunk_id" not in table and "next_chunk_id" not in table
    assert c["next_chunk_id"] == "d" and "previous_chunk_id" not in c
    assert d["previous_chunk_id"] == "c" and "next_chunk_id" not in d
    assert [item.metadata["sequence_index"] for item in annotated.chunks] == list(range(5))
    assert all(item.metadata["adjacency_version"] == 1 for item in annotated.chunks)
    assert annotate_pdf_adjacency(annotated) == annotated
    assert original.chunks[0].metadata == {}


@pytest.mark.parametrize("right", [
    chunk("b", 3), chunk("b", 0), chunk("b", reading_order_reliable=False),
    replace(chunk("b"), source_page=None, source_pages=()),
    chunk("b", kind="image"),
])
def test_unreliable_unknown_or_nontext_boundaries_break_links(right) -> None:
    annotated = annotate_pdf_adjacency(result(chunk("a", next_chunk_id="stale"), right))
    assert "next_chunk_id" not in annotated.chunks[0].metadata
    assert "previous_chunk_id" not in annotated.chunks[1].metadata


@pytest.mark.parametrize("chunks", [
    (chunk("a"), chunk("a")),
    (chunk(""),),
    (replace(chunk("a"), source_file="other.pdf"),),
])
def test_invalid_ids_or_sources_fail_before_ingestion(chunks) -> None:
    with pytest.raises(ValueError):
        annotate_pdf_adjacency(result(*chunks))


def test_zero_based_pdf_pages_do_not_create_links() -> None:
    parsed = annotate_pdf_adjacency(result(chunk("a", 0), chunk("b", 0)))
    assert "next_chunk_id" not in parsed.chunks[0].metadata


@pytest.mark.asyncio
async def test_dispatch_and_chunk_store_preserve_adjacency(tmp_path) -> None:
    class Parser:
        async def parse(self, request):
            return result(chunk("a"), chunk("b", 2))

    service = DocumentParsingService(pdf_parser=Parser(), other_parser=Parser())
    parsed = await service.parse(ParseRequest(file_path="report.pdf"))
    assert parsed.chunks[0].metadata["next_chunk_id"] == "b"
    documents = parse_result_to_documents(parsed, original_path="report.pdf")
    assert documents[0].metadata.to_storage_dict()["next_chunk_id"] == "b"
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    store.write(documents, batch_label="test", global_offset=0)
    stored = await store.list_chunks()
    assert stored[0].metadata["next_chunk_id"] == "b"
    assert stored[1].metadata["previous_chunk_id"] == "a"
