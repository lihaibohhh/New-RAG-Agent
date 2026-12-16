"""结构化PDF的邻接、原始边界和入库引用回归。"""
from dataclasses import replace
import json

import pytest

from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.ingestion.contracts import ParseResult, ParsedChunk
from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentProcessor, FigureBlock, ParsedDocument,
    SourceRegion, TableBlock, TableCell, TextBlock, to_parse_result,
)
from knowledge.ingestion.parsing import annotate_pdf_adjacency, parse_result_to_documents


def info(identifier, page=1, *, reliable=True):
    return BlockInfo(identifier, "report", (SourceRegion(page),) if page else (),
                     issues=() if reliable else ("reading_order_unavailable",))


def text(identifier, page=1, *, reliable=True):
    return TextBlock(info(identifier, page, reliable=reliable), f"正文 {identifier}")


def parsed(*blocks):
    document = ParsedDocument("report", "report.pdf", "test", blocks)
    return to_parse_result(DocumentProcessor(count_tokens=len).process(document))


def table(identifier, page):
    return TableBlock(info(identifier, page), 2, 1, (
        TableCell(0, 1, 0, 1, "Metric", column_header=True),
        TableCell(1, 2, 0, 1, "100"),
    ))


def test_neighbors_cross_pages_but_never_skip_tables():
    original = parsed(text("a"), text("b", 2), table("t", 2), text("c", 2), text("d", 3))
    annotated = annotate_pdf_adjacency(original)
    a, b, c, d = [item for item in annotated.chunks if item.doc_type == "text"]
    assert a.metadata["next_chunk_id"] == b.chunk_id
    assert "next_chunk_id" not in b.metadata and "previous_chunk_id" not in c.metadata
    assert c.metadata["next_chunk_id"] == d.chunk_id
    assert d.metadata["previous_chunk_id"] == c.chunk_id
    assert all(item.metadata["adjacency_version"] == 3 for item in annotated.chunks)
    assert annotate_pdf_adjacency(annotated) == annotated
    assert "sequence_index" not in original.chunks[0].metadata


@pytest.mark.parametrize("right", [text("b", 3), text("b", None), text("b", 2, reliable=False)])
def test_unreliable_unknown_or_missing_page_boundaries_break_links(right):
    result = parsed(text("a"), right)
    assert "next_chunk_id" not in result.chunks[0].metadata
    assert "previous_chunk_id" not in result.chunks[-1].metadata


@pytest.mark.parametrize("barrier", [
    FigureBlock(info("image")),
    TextBlock(replace(info("toc"), role="toc"), "目录"),
    TextBlock(replace(info("excluded"), quality_state="excluded"), "隔离文字"),
])
def test_unindexed_blocks_still_break_adjacency(barrier):
    result = parsed(text("a"), barrier, text("b", 2))
    assert len(result.chunks) == 2
    assert "next_chunk_id" not in result.chunks[0].metadata
    assert "previous_chunk_id" not in result.chunks[1].metadata


def raw_chunk(identifier="a", source="report.pdf", **metadata):
    return ParsedChunk("正文", source, 1, (1,), identifier, metadata=metadata)


@pytest.mark.parametrize("chunks", [
    (raw_chunk(), raw_chunk()), (raw_chunk(""),), (raw_chunk(source="other.pdf"),),
])
def test_invalid_ids_or_sources_fail_before_ingestion(chunks):
    with pytest.raises(ValueError):
        annotate_pdf_adjacency(ParseResult("report.pdf", "test", chunks))


def test_old_chunk_order_does_not_recreate_neighbor_links():
    original = ParseResult("report.pdf", "test", (
        raw_chunk("a", next_chunk_id="b", adjacency_version=1), raw_chunk("b"),
    ))
    result = annotate_pdf_adjacency(original)
    assert "next_chunk_id" not in result.chunks[0].metadata
    assert "previous_chunk_id" not in result.chunks[1].metadata


def test_merged_heading_stops_previous_section_but_keeps_its_own_continuation():
    heading = TextBlock(replace(info("h", 2), role="heading"), "第二节 业务展望")
    result = parsed(text("a"), heading, text("b", 2), text("c", 3))
    a, merged, c = result.chunks
    assert json.loads(merged.metadata["block_ids_json"]) == ["h", "b"]
    assert "next_chunk_id" not in a.metadata
    assert "previous_chunk_id" not in merged.metadata
    assert merged.metadata["section_id"] == c.metadata["section_id"] == "h"
    assert merged.metadata["next_chunk_id"] == c.chunk_id


@pytest.mark.parametrize("reliable", [True, False])
def test_only_reliable_text_furniture_may_be_crossed(reliable):
    footer = TextBlock(replace(info("footer", reliable=reliable), role="furniture"), "页脚")
    header = TextBlock(replace(info("header", 2, reliable=reliable), role="furniture"), "页眉")
    result = parsed(text("a"), footer, header, text("b", 2))
    a, b = result.chunks
    assert (a.metadata.get("next_chunk_id") == b.chunk_id) is reliable


def test_image_furniture_is_not_skipped_as_a_text_margin():
    result = parsed(text("a"), FigureBlock(replace(info("logo"), role="furniture")), text("b", 2))
    assert all("next_chunk_id" not in c.metadata and "previous_chunk_id" not in c.metadata
               for c in result.chunks)


def test_version_two_links_are_not_trusted_after_boundary_fix():
    result = annotate_pdf_adjacency(ParseResult("report.pdf", "test", (
        raw_chunk(next_chunk_id="b", adjacency_version=2, adjacent_table_block_ids_json='["t"]'),
    )))
    assert "next_chunk_id" not in result.chunks[0].metadata
    assert "adjacent_table_block_ids_json" not in result.chunks[0].metadata


@pytest.mark.asyncio
async def test_chunk_store_preserves_structured_adjacency(tmp_path):
    result = parsed(text("a"), text("b", 2))
    a, b = result.chunks
    documents = parse_result_to_documents(result, original_path="report.pdf")
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    store.write(documents, batch_label="test", global_offset=0)
    store.finish_ingestion(success=True)
    stored = {c.chunk_id: c for c in await store.list_chunks()}
    assert stored[a.chunk_id].metadata["next_chunk_id"] == b.chunk_id
    assert stored[b.chunk_id].metadata["previous_chunk_id"] == a.chunk_id
    assert stored[a.chunk_id].metadata["adjacency_version"] == 3
