"""统一PDF准入、整篇接管、失败隔离和Local早停的离线回归。"""

from dataclasses import replace
import json

import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    AssetRef, BlockInfo, DocumentParseResult, DocumentProcessor, FigureBlock,
    JsonDocumentStore, ParsedDocument, SourceRegion, TableBlock, TableCell, TextBlock,
)
from knowledge.ingestion.infrastructure.parsing.document_support import document_id
from knowledge.ingestion.infrastructure.parsing.local_pdf import LocalPdfParserAdapter
from knowledge.ingestion.parsing import DocumentParsingService
from knowledge.ingestion.pdf_routing import PdfParserRouter, PdfProfile
from knowledge.ingestion.quality import (
    PdfQualityError, QualityFinding, QualityReport, apply_quality_decisions,
    assess_document_quality, assess_processing_quality,
)
from knowledge.ingestion.service import _parse_one


@pytest.fixture
def sample(tmp_path):
    import fitz

    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((60, 80), "Business overview and financial data. " * 3, fontsize=6)
        for x in (50, 230, 380, 550):
            page.draw_line((x, 170), (x, 270))
        for y in (170, 220, 270):
            page.draw_line((50, y), (550, y))
        for x, value in ((60, "Issuer"), (250, "Assets"), (400, "Ratio")):
            page.insert_text((x, 200), value)
        for x, value in ((60, "COMPANY_ALPHA"), (250, "100"), (400, "0.85")):
            page.insert_text((x, 250), value)
        pdf.new_page(width=600, height=800).insert_text((60, 80), "Second page text " * 8, fontsize=6)
        pdf.save(path)
    store = JsonDocumentStore(tmp_path / "evidence")
    identifier = document_id(str(path))

    def info(name, page=1):
        return BlockInfo(name, identifier, (SourceRegion(page, (.08, .2125, .92, .3375)),))

    cells = tuple(TableCell(row, row + 1, col, col + 1, value, column_header=row == 0)
                  for row, values in enumerate((("Issuer", "Assets", "Ratio"), ("COMPANY_ALPHA", "100", "0.85")))
                  for col, value in enumerate(values))
    good = ParsedDocument(identifier, path.name, "local", (
        TextBlock(info("intro"), "Business overview " * 20),
        TableBlock(info("table"), 2, 3, cells),
        TextBlock(info("second", 2), "Second page text " * 20),
    ), page_count=2, source_pdf=store.reference_source_pdf(path),
        raw_parse_asset=store.save_asset(b'{}', media_type="application/json"))
    return path, store, good


class Adapter:
    def __init__(self, document=None, *, error=False):
        self.document, self.error, self.calls = document, error, []

    async def parse_document(self, request, *, store, precheck_tables=False):
        self.calls.append((request, precheck_tables))
        if self.error:
            raise RuntimeError("synthetic failure")
        return self.document


def router(local, docling, **kwargs):
    return PdfParserRouter(local_parser=local, docling_parser=docling,
                           profile_provider=lambda *_: PdfProfile(2, 10, 500),
                           docling_enabled=kwargs.pop("docling_enabled", True), **kwargs)


def missing_edges(document):
    table = document.blocks[1]
    return replace(document, blocks=(document.blocks[0], replace(table, cells=tuple(
        c for c in table.cells if c.row_start == 0 or c.column_start == 1
    )), document.blocks[2]))


def test_native_page_text_detects_lost_first_and_last_fields_even_with_good_headers(sample):
    _, store, good = sample
    assert assess_document_quality(good, store).accepted
    bad = missing_edges(good)
    report = assess_document_quality(bad, store)
    assert report.accepted and report.needs_takeover
    assert report.excluded_block_ids == ("table",)
    missing = next(f for f in report.findings if f.code == "table_native_text_missing")
    assert missing.page == 1 and missing.block_id == "table"
    assert missing.details["missing_chars"] >= 8


@pytest.mark.parametrize("field,code", [("source_pdf", "source_pdf_unavailable"),
                                        ("raw_parse_asset", "raw_parse_asset_unavailable")])
def test_missing_source_evidence_cannot_pass(sample, field, code):
    _, store, good = sample
    report = assess_document_quality(replace(good, **{field: None}), store)
    assert not report.accepted
    assert any(f.code == code and f.severity == "error" for f in report.findings)


@pytest.mark.parametrize("change", ["missing", "same_size"])
def test_source_changed_after_parse_is_rejected_by_quality_gate(sample, change):
    path, store, good = sample
    if change == "missing":
        path.unlink()
    else:
        path.write_bytes(b"X" * path.stat().st_size)
    report = assess_document_quality(good, store)
    assert not report.accepted
    assert any(f.code == "source_pdf_unavailable" for f in report.findings)


def test_wide_table_and_empty_cells_alone_do_not_fail(sample):
    _, store, good = sample
    table = good.blocks[1]
    extra = tuple(TableCell(r, r + 1, c, c + 1, f"Field{c}" if r == 0 else "",
                            column_header=r == 0) for r in (0, 1) for c in range(3, 36))
    wide = replace(table, column_count=36, cells=table.cells + extra)
    report = assess_document_quality(replace(good, blocks=(good.blocks[0], wide, good.blocks[2])), store)
    assert report.accepted


def test_unconfirmed_headers_and_unmapped_columns_require_takeover_or_degraded_use(sample):
    _, store, good = sample
    table = good.blocks[1]
    for cells, code in [
        (tuple(replace(c, column_header=None) for c in table.cells), "table_headers_unconfirmed"),
        (tuple(c for c in table.cells if not (c.row_start == 0 and c.column_start == 2)), "table_columns_unmapped"),
    ]:
        report = assess_document_quality(replace(good, blocks=(replace(table, cells=cells),)), store)
        assert report.accepted and report.needs_takeover
        assert report.uncertain_block_ids == ("table",)
        assert any(f.code == code and f.severity == "warning" for f in report.findings)


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", ["auto", "local"])
async def test_one_bad_table_transfers_entire_original_request_once(sample, hint):
    path, store, good = sample
    local = Adapter(missing_edges(good))
    docling = Adapter(replace(good, parser_name="docling"))
    result = await router(local, docling).parse_document(ParseRequest(str(path), parser_hint=hint), store=store)
    assert result.document.parser_name == "docling"
    assert len(local.calls) == len(docling.calls) == 1
    assert local.calls[0][1] is True
    assert docling.calls[0][0].file_path == str(path)
    assert result.document.blocks == good.blocks
    audit = store.load_quality_audit(good.document_id)
    assert [a["parser"] for a in audit["attempts"]] == ["local", "docling"]
    snapshots = [json.loads(store.load_asset(AssetRef(**a["document_snapshot"]))) for a in audit["attempts"]]
    assert len(snapshots[0]["blocks"][1]["cells"]) == 4
    assert len(snapshots[1]["blocks"][1]["cells"]) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_good_local_document_passes_without_docling(sample, enabled):
    path, store, good = sample
    local, docling = Adapter(good), Adapter(error=True)
    result = await router(local, docling, docling_enabled=enabled).parse_document(ParseRequest(str(path)), store=store)
    assert result.document.parser_name == "local" and not docling.calls


@pytest.mark.asyncio
async def test_failed_docling_never_returns_rejected_local(sample):
    path, store, good = sample
    local, docling = Adapter(missing_edges(good)), Adapter(error=True)
    with pytest.raises(PdfQualityError, match="不回填Local"):
        await router(local, docling).parse_document(ParseRequest(str(path)), store=store)
    assert len(local.calls) == len(docling.calls) == 1
    assert store.load_quality_audit(good.document_id)["status"] == "rejected"


@pytest.mark.asyncio
async def test_disabled_docling_and_explicit_local_do_not_bypass_gate(sample):
    path, store, good = sample
    docling = Adapter(replace(good, parser_name="docling"))
    with pytest.raises(PdfQualityError, match="Docling未启用"):
        await router(Adapter(missing_edges(good)), docling, docling_enabled=False).parse_document(
            ParseRequest(str(path), parser_hint="local"), store=store
        )
    assert not docling.calls


@pytest.mark.asyncio
async def test_docling_has_the_same_coverage_gate_and_no_reverse_fallback(sample):
    path, store, good = sample
    local = Adapter(good)
    service = DocumentParsingService(
        pdf_parser=router(local, Adapter(replace(missing_edges(good), parser_name="docling"))),
        other_parser=object(), document_store=store, processor=DocumentProcessor(count_tokens=len),
    )
    result = await service.parse(ParseRequest(str(path), parser_hint="docling"))
    assert result.chunks and all(c.doc_type == "text" for c in result.chunks)
    assert store.load(good.document_id).blocks[1].info.quality_state == "excluded"
    assert store.load_quality_audit(good.document_id)["status"] == "accepted_partial"
    assert not local.calls


@pytest.mark.asyncio
async def test_local_precheck_stops_before_later_pages_and_preserves_full_source_pdf(sample):
    path, store, _ = sample
    adapter = LocalPdfParserAdapter()
    full = await adapter.parse_document(ParseRequest(str(path)), store=store)
    early = await adapter.parse_document(ParseRequest(str(path)), store=store, precheck_tables=True)
    assert any(r.page == 2 for b in full.blocks for r in b.info.regions)
    assert not any(r.page == 2 for b in early.blocks for r in b.info.regions)
    assert early.page_count == 2
    assert early.warnings[0].startswith("local_precheck_aborted:")
    assert store.resolve_source_pdf(early.source_pdf).read_bytes() == path.read_bytes()
    assert not assess_document_quality(early, store).accepted


@pytest.mark.asyncio
async def test_precheck_does_not_change_accepted_text_document_order(tmp_path):
    import fitz

    path = tmp_path / "text_only.pdf"
    with fitz.open() as pdf:
        for index in range(2):
            page = pdf.new_page()
            page.insert_text((60, 80), f"Page {index + 1}: " + "Ordinary report text. " * 4, fontsize=6)
        pdf.save(path)
    store = JsonDocumentStore(tmp_path / "evidence")
    adapter = LocalPdfParserAdapter()
    plain = await adapter.parse_document(ParseRequest(str(path)), store=store)
    checked = await adapter.parse_document(ParseRequest(str(path)), store=store, precheck_tables=True)
    assert plain == checked
    processor = DocumentProcessor(count_tokens=len)
    assert processor.process(plain).units == processor.process(checked).units


@pytest.mark.asyncio
async def test_final_gate_blocks_processing_without_search_entries(sample):
    path, store, good = sample
    figure_doc = replace(good, parser_name="docling", blocks=(FigureBlock(good.blocks[0].info),))
    parser = router(Adapter(good), Adapter(figure_doc), mode="docling")
    service = DocumentParsingService(pdf_parser=parser, other_parser=object(), document_store=store,
                                    processor=DocumentProcessor(count_tokens=len))
    with pytest.raises(PdfQualityError, match="最终统一"):
        await service.parse(ParseRequest(str(path)))
    audit = store.load_quality_audit(good.document_id)
    assert audit["status"] == "rejected"
    assert audit["final_processing_quality"]["accepted"] is False


def test_final_gate_quarantines_bad_block_even_if_router_is_substituted(sample):
    path, store, good = sample

    class UncheckedRouter:
        async def parse_document(self, request, *, store):
            bad = missing_edges(good)
            return DocumentParseResult(bad, "disabled")

    service = DocumentParsingService(pdf_parser=UncheckedRouter(), other_parser=object(), document_store=store,
                                    processor=DocumentProcessor(count_tokens=len))
    _, _, documents, error, _, _ = _parse_one((str(path), "hash", str(path.parent), service))
    assert documents and error is None
    assert all(d.metadata.doc_type == "text" for d in documents)
    assert all(d.metadata.get("document_quality_state") == "accepted_partial" for d in documents)
    assert store.load_quality_audit(good.document_id)["status"] == "accepted_partial"


def service_for(store, document):
    return DocumentParsingService(
        pdf_parser=router(Adapter(error=True), Adapter(document), mode="docling"),
        other_parser=object(), document_store=store, processor=DocumentProcessor(count_tokens=len),
    )


@pytest.mark.asyncio
async def test_unknown_headers_trigger_local_takeover_but_final_docling_can_degrade(sample):
    path, store, good = sample
    unknown = replace(good.blocks[1], cells=tuple(replace(c, column_header=None) for c in good.blocks[1].cells))
    local = Adapter(replace(good, blocks=(good.blocks[0], unknown, good.blocks[2])))
    native = Adapter(replace(local.document, parser_name="docling"))
    parser = DocumentParsingService(pdf_parser=router(local, native), other_parser=object(), document_store=store,
                                    processor=DocumentProcessor(count_tokens=len))
    result = await parser.parse(ParseRequest(str(path)))
    assert len(local.calls) == len(native.calls) == 1 and result.parser_name == "docling"
    tables = [c for c in result.chunks if c.doc_type == "table"]
    assert tables and all("关系未确认" in c.content and c.metadata["quality_state"] == "uncertain" for c in tables)
    assert all("adjacent_table_block_ids_json" not in c.metadata for c in result.chunks)
    saved = store.load(good.document_id)
    assert saved.blocks[1].cells == unknown.cells  # 不猜首行为表头，也不改原数值。
    assert saved.blocks[1].info.quality_state == "uncertain"
    assert saved.blocks[1].info.quality_reasons == ("table_headers_unconfirmed",)
    assert store.load_quality_audit(good.document_id)["status"] == "accepted_with_warnings"


@pytest.mark.asyncio
async def test_degraded_table_is_readable_with_notice_but_not_automatically_supplemented(sample):
    from knowledge.contracts import KnowledgeDocument
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
    from knowledge.ingestion.parsing import parse_result_to_documents
    from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader
    from react_agent.agent.context_management.neighbors import expand_neighbor_context
    from tests.test_chunk_lookup_and_neighbors import dependencies, state_with

    path, store, good = sample
    unknown = replace(good.blocks[1], cells=tuple(replace(c, column_header=None) for c in good.blocks[1].cells))
    result = await service_for(store, replace(good, parser_name="docling", blocks=(good.blocks[0], unknown))).parse(
        ParseRequest(str(path)))
    documents = parse_result_to_documents(result, original_path=str(path))
    # 模拟已有锚点仍带旧关联引用，回取层也必须提供质量标志，自动补充不得依赖分块层过滤。
    documents.append(KnowledgeDocument("相邻正文", metadata={
        "chunk_id": "stale_text", "source_file": good.source_file, "doc_type": "text",
        "document_id": good.document_id, "adjacent_table_block_ids_json": '["table"]',
    }, document_id="stale_text"))
    corpus = SQLiteChunkStoreAdapter(database_path=str(store.root.parent / "chunks.sqlite3"))
    corpus.write(documents, batch_label="test", global_offset=0)
    corpus.finish_ingestion(success=True)
    reader = TableEvidenceReader(corpus=corpus, root=store.root)
    (evidence,) = await reader.read("stale_text")
    assert not evidence.truncated and "关系未确认" in evidence.content
    assert "table_relations_unconfirmed" in evidence.issues
    state = state_with(["stale_text"])
    expanded = await expand_neighbor_context(state, replace(dependencies(corpus.get_chunks_by_ids), table_reader=reader.read))
    assert expanded.messages[-1].content == state.messages[-1].content


@pytest.mark.asyncio
async def test_quarantined_table_cannot_be_read_through_old_body_or_table_references(sample):
    from knowledge.contracts import KnowledgeDocument
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
    from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader

    path, store, good = sample
    result = await service_for(store, replace(missing_edges(good), parser_name="docling")).parse(ParseRequest(str(path)))
    assert result.chunks and all(c.doc_type == "text" for c in result.chunks)
    corpus = SQLiteChunkStoreAdapter(database_path=str(store.root.parent / "stale.sqlite3"))
    records = [KnowledgeDocument("旧引用", metadata={
        "chunk_id": identifier, "source_file": good.source_file, "doc_type": kind,
        "document_id": good.document_id, field: '["table"]',
    }, document_id=identifier) for identifier, kind, field in (
        ("old_text", "text", "adjacent_table_block_ids_json"), ("old_table", "table", "block_ids_json"),
    )]
    corpus.write(records, batch_label="test", global_offset=0)
    corpus.finish_ingestion(success=True)
    reader = TableEvidenceReader(corpus=corpus, root=store.root)
    assert await reader.read("old_text", table_block_id="table") == ()
    assert await reader.read("old_table") == ()
    saved = store.load(good.document_id)
    assert saved.blocks[1].cells == missing_edges(good).blocks[1].cells
    assert saved.blocks[1].info.quality_state == "excluded"


def test_quarantine_preserves_raw_boundary_and_does_not_join_body_over_the_table(sample):
    from knowledge.ingestion.document_processing import to_parse_result

    _, store, good = sample
    bad = missing_edges(good)
    bad = replace(bad, blocks=(*bad.blocks[:2], replace(bad.blocks[2], info=replace(bad.blocks[2].info,
        regions=bad.blocks[0].info.regions))))
    report = assess_document_quality(bad, store)
    marked = apply_quality_decisions(bad, report)
    processed = DocumentProcessor(count_tokens=len).process(marked)
    assert len(processed.document.blocks) == 3 and len(processed.units) == 2
    for chunk in to_parse_result(processed).chunks:
        assert "previous_chunk_id" not in chunk.metadata and "next_chunk_id" not in chunk.metadata
        assert "adjacent_table_block_ids_json" not in chunk.metadata
    assert apply_quality_decisions(marked, report) == marked


@pytest.mark.asyncio
async def test_excluded_context_cannot_leak_into_other_table_search_text(sample):
    from knowledge.ingestion.document_processing import RelatedContext

    path, store, good = sample
    bad_note = TextBlock(BlockInfo("bad_note", good.document_id), "不可从这个无来源说明泄露的文字")
    table = replace(good.blocks[1], context=RelatedContext(text_ids=("bad_note",)))
    result = await service_for(store, replace(good, parser_name="docling", blocks=(bad_note, table))).parse(ParseRequest(str(path)))
    assert result.chunks
    assert all("泄露" not in c.content and json.loads(c.metadata["context_text_ids_json"]) == [] for c in result.chunks)
    assert store.load(good.document_id).blocks[1].context.text_ids == ("bad_note",)


def test_final_processing_gate_rejects_accidentally_indexed_quarantined_blocks(sample):
    from knowledge.ingestion.document_processing import ProcessingResult

    _, _, good = sample
    report = QualityReport(good.document_id, good.parser_name, (
        QualityFinding("table_structure_missing", "error", "table", scope="block"),
    ))
    healthy = DocumentProcessor(count_tokens=len).process(good)
    result = ProcessingResult(apply_quality_decisions(good, report), healthy.units)
    checked = assess_processing_quality(result)
    assert not checked.accepted and any(f.code == "excluded_block_indexed" for f in checked.findings)


def test_uncertain_table_cannot_be_exposed_without_a_visible_notice(sample):
    from knowledge.ingestion.document_processing import ProcessingResult

    _, _, good = sample
    report = QualityReport(good.document_id, good.parser_name, (
        QualityFinding("table_headers_unconfirmed", "warning", "table", scope="block"),
    ))
    ordinary = DocumentProcessor(count_tokens=len).process(good)
    checked = assess_processing_quality(ProcessingResult(apply_quality_decisions(good, report), ordinary.units))
    assert not checked.accepted and any(f.code == "uncertain_table_notice_missing" for f in checked.findings)


@pytest.mark.asyncio
async def test_document_with_only_quarantined_table_still_fails_instead_of_empty_success(sample):
    path, store, good = sample
    bad = replace(missing_edges(good), parser_name="docling", blocks=(missing_edges(good).blocks[1],))
    with pytest.raises(PdfQualityError, match="最终统一"):
        await service_for(store, bad).parse(ParseRequest(str(path)))
    audit = store.load_quality_audit(good.document_id)
    assert audit["status"] == "rejected" and audit["quality_summary"]["excluded_blocks"] == 1


def test_partial_ingestion_reports_quality_and_remembers_processed_file(sample, monkeypatch):
    from types import SimpleNamespace
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
    from knowledge.ingestion.infrastructure.storage import JsonIngestionManifestAdapter
    from knowledge.ingestion.service import IngestionPipeline
    from knowledge.settings import IngestionBatchSettings

    path, store, good = sample
    source = path.parent / "input"
    source.mkdir()
    copied = source / path.name
    copied.write_bytes(path.read_bytes())
    monkeypatch.setattr("knowledge.ingestion.service.summarize_last_run", lambda: None)
    notifications = []

    async def notify():
        notifications.append(True)

    manifest = JsonIngestionManifestAdapter(path.parent / "manifest.json")
    pipeline = IngestionPipeline(
        writer=SQLiteChunkStoreAdapter(database_path=str(path.parent / "partial.sqlite3")), manifest=manifest,
        preflight=SimpleNamespace(ensure_ready=lambda: None),
        document_parser=service_for(store, replace(missing_edges(good), parser_name="docling")),
        index_changed=SimpleNamespace(notify_index_changed=notify), config=IngestionBatchSettings(workers=1),
    )
    result = pipeline.ingest_sync(str(source))
    assert result.status == "completed" and result.chunks_written > 0
    assert result.details["quality_files"] == [{"source_file": path.name, "status": "accepted_partial",
                                               "excluded_blocks": 1, "uncertain_blocks": 0}]
    assert result.cache_invalidated and notifications == [True] and str(copied) in manifest.load()
    assert pipeline.ingest_sync(str(source)).status == "up_to_date"
