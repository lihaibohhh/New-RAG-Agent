"""正式PDF编排、路由回退与证据优先保存的离线验证。"""

from dataclasses import replace
import json
import multiprocessing
import pickle

import pytest

from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.ingestion.contracts import ParseRequest, ParseResult, ParsedChunk
from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentProcessor, FigureBlock, JsonDocumentStore,
    ParsedDocument, SourceRegion, TableBlock, TableCell, TextBlock,
)
from knowledge.ingestion.infrastructure.parsing.tokenization import TokenizerTokenCounter
from knowledge.ingestion.parsing import DocumentParsingService, parse_result_to_documents
from knowledge.ingestion.pdf_routing import (
    PdfExcludedError, PdfParserRouter, PdfProfile, assess_local_parse_quality,
)
from knowledge.ingestion.runtime import LocalIngestionService
from knowledge.ingestion.service import _parse_one
from knowledge.settings import DoclingSettings, IngestionSettings, KnowledgeSettings


class FakeParser:
    def __init__(self, name, *, text="正文" * 100, error=False):
        self.name, self.text, self.error = name, text, error
        self.calls = []

    async def parse_document(self, request, *, store, precheck_tables=False):
        self.calls.append(request)
        if self.error:
            raise RuntimeError("synthetic parser failure")
        import fitz

        with fitz.open() as pdf:
            pdf.new_page().insert_text((50, 80), "Synthetic source PDF for offline tests")
            source_path = store.root.parent / "fixture.pdf"
            source_path.write_bytes(pdf.tobytes())
            source = store.reference_source_pdf(source_path)
        raw = store.save_asset(b'{"offline_fake":true}', media_type="application/json")
        return ParsedDocument(
            "report", "report.pdf", self.name,
            (TextBlock(BlockInfo("text", "report", (SourceRegion(1),)), self.text),),
            page_count=1,
            source_pdf=source, raw_parse_asset=raw,
        )

    async def parse(self, request):
        raise AssertionError("正式PDF链路不应使用旧parse/Chunk接口")


def profile_provider(*args):
    return PdfProfile(1, 100, 500)


def router(local=None, docling=None, **kwargs):
    return PdfParserRouter(
        local_parser=local or FakeParser("local"),
        docling_parser=docling or FakeParser("docling"),
        docling_enabled=True, profile_provider=profile_provider, **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("hint,ocr,expected,actual_ocr", [
    ("local", "auto", "local", "disabled"),
    ("docling", "disabled", "docling", "disabled"),
    ("auto", "force", "docling", "force"),
    ("auto", "auto", "local", "disabled"),
])
async def test_structured_route_preserves_explicit_policy(tmp_path, hint, ocr, expected, actual_ocr):
    result = await router().parse_document(
        ParseRequest("report.pdf", parser_hint=hint, ocr_policy=ocr),
        store=JsonDocumentStore(tmp_path),
    )
    assert result.document.parser_name == expected
    assert result.ocr_policy == actual_ocr
    assert result.route_reasons


@pytest.mark.asyncio
async def test_low_raw_text_triggers_takeover_and_preserves_disabled_ocr(tmp_path):
    local, docling = FakeParser("local", text="少量"), FakeParser("docling")
    result = await router(local, docling).parse_document(
        ParseRequest("report.pdf", ocr_policy="disabled"), store=JsonDocumentStore(tmp_path)
    )
    assert result.document.parser_name == "docling"
    assert docling.calls[0].ocr_policy == "disabled"
    assert any("质量未达标" in reason for reason in result.route_reasons)


@pytest.mark.asyncio
async def test_takeover_failure_always_rejects(tmp_path):
    parser = router(FakeParser("local", text="少量"), FakeParser("docling", error=True))
    with pytest.raises(RuntimeError, match="不回填Local"):
        await parser.parse_document(ParseRequest("report.pdf"), store=JsonDocumentStore(tmp_path))
    assert JsonDocumentStore(tmp_path).load_quality_audit("report")["status"] == "rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", ["auto", "docling"])
async def test_docling_failure_never_falls_back_when_disallowed(tmp_path, hint):
    local = FakeParser("local")
    parser = router(local, FakeParser("docling", error=True))
    with pytest.raises(RuntimeError, match="Docling"):
        await parser.parse_document(ParseRequest("report.pdf", parser_hint=hint, ocr_policy="force"),
                                    store=JsonDocumentStore(tmp_path))
    assert not local.calls


@pytest.mark.asyncio
async def test_docling_failure_does_not_reverse_fallback_even_when_not_strict(tmp_path):
    local = FakeParser("local")
    with pytest.raises(RuntimeError, match="不回填Local"):
        await router(local, FakeParser("docling", error=True)).parse_document(
            ParseRequest("report.pdf", ocr_policy="force"), store=JsonDocumentStore(tmp_path)
        )
    assert not local.calls


@pytest.mark.asyncio
async def test_page_limit_excludes_before_any_parser_call(tmp_path):
    local, docling = FakeParser("local"), FakeParser("docling")
    parser = router(local, docling)
    parser._profile_provider = lambda *_: PdfProfile(201, 1, 500)
    with pytest.raises(PdfExcludedError):
        await parser.parse_document(ParseRequest("report.pdf"), store=JsonDocumentStore(tmp_path))
    assert not local.calls and not docling.calls


def test_quality_counts_raw_cells_once_and_images_do_not_fake_text_coverage():
    from knowledge.ingestion.document_processing import DocumentParseResult

    table = TableBlock(BlockInfo("t", "report", (SourceRegion(1),)), 2, 1, (
        TableCell(0, 1, 0, 1, "字段", column_header=True),
        TableCell(1, 2, 0, 1, "100"),
    ))
    figure = FigureBlock(BlockInfo("f", "report", (SourceRegion(2),)))
    document = ParsedDocument("report", "report.pdf", "local", (table, figure), page_count=2)
    result = DocumentParseResult(document, "disabled")
    quality = assess_local_parse_quality(result, PdfProfile(2, 1, 1))
    assert quality.chars_per_page == len("字段\n100") / 2
    assert quality.page_coverage == .5
    assert not quality.acceptable
    empty_quality = assess_local_parse_quality(replace(result, document=replace(document, blocks=(figure,))),
                                               PdfProfile(2, 1, 1))
    assert empty_quality.chars_per_page == 0
    assert empty_quality.page_coverage == 0


@pytest.mark.asyncio
async def test_unknown_profile_does_not_accept_textless_image_as_sufficient(tmp_path):
    class Images(FakeParser):
        async def parse_document(self, request, *, store, precheck_tables=False):
            document = await super().parse_document(request, store=store)
            return replace(document, blocks=(FigureBlock(BlockInfo("f", "report", (SourceRegion(1),))),))

    def broken_profile(*args):
        raise ValueError("cannot inspect")

    parser = router(Images("local"))
    parser._profile_provider = broken_profile
    result = await parser.parse_document(ParseRequest("report.pdf"), store=JsonDocumentStore(tmp_path))
    assert result.document.parser_name == "docling"


@pytest.mark.asyncio
async def test_evidence_exists_before_tokenization_and_ids_survive_sqlite(tmp_path):
    store = JsonDocumentStore(tmp_path / "evidence")

    def counter(text):
        assert store.load("report").blocks[0].text == "正文" * 100
        return len(text)

    service = DocumentParsingService(pdf_parser=router(), other_parser=object(),
                                    document_store=store,
                                    processor=DocumentProcessor(count_tokens=counter, max_tokens=64))
    parsed = await service.parse(ParseRequest("report.pdf"))
    assert parsed.processing_time > 0 and parsed.ocr_policy == "disabled"
    assert parsed.route_reasons
    documents = parse_result_to_documents(parsed, original_path="report.pdf")
    chunks = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    chunks.write(documents, batch_label="test", global_offset=0)
    chunks.finish_ingestion(success=True)
    stored = await chunks.list_chunks()
    assert len(stored) == len(documents)
    assert all(len(item.content) <= 64 for item in stored)
    for index, item in enumerate(stored):
        raw = store.load(item.metadata["document_id"])
        assert json.loads(item.metadata["block_ids_json"]) == [raw.blocks[0].info.block_id]
        assert item.metadata.source.source_page == 1
        assert item.metadata["adjacency_version"] == 3
        if index + 1 < len(stored):
            assert item.metadata["next_chunk_id"] == stored[index + 1].chunk_id
        else:
            assert "next_chunk_id" not in item.metadata


def test_failed_evidence_save_returns_no_indexable_documents(tmp_path):
    class BrokenStore(JsonDocumentStore):
        def save(self, document):
            raise OSError("evidence disk full")

    service = DocumentParsingService(pdf_parser=router(), other_parser=object(),
                                    document_store=BrokenStore(tmp_path),
                                    processor=DocumentProcessor(count_tokens=len))
    _, _, documents, error, _, _ = _parse_one(("report.pdf", "hash", ".", service))
    assert documents == [] and "evidence disk full" in error


@pytest.mark.asyncio
async def test_failed_processing_retains_raw_evidence(tmp_path):
    def broken_counter(text):
        raise RuntimeError("tokenizer unavailable")

    store = JsonDocumentStore(tmp_path)
    service = DocumentParsingService(pdf_parser=router(), other_parser=object(), document_store=store,
                                    processor=DocumentProcessor(count_tokens=broken_counter))
    with pytest.raises(RuntimeError, match="tokenizer unavailable"):
        await service.parse(ParseRequest("report.pdf"))
    assert store.load("report").blocks


@pytest.mark.asyncio
async def test_other_documents_keep_legacy_path_without_creating_evidence(tmp_path):
    class Other:
        async def parse(self, request):
            assert request.parser_hint == "local" and request.ocr_policy == "disabled"
            return ParseResult("notes.md", "other", (ParsedChunk("正文", "notes.md", None, (), "md"),))

    path = tmp_path / "evidence"
    service = DocumentParsingService(pdf_parser=object(), other_parser=Other(),
                                    document_store=JsonDocumentStore(path),
                                    processor=DocumentProcessor(count_tokens=len))
    assert (await service.parse(ParseRequest("notes.md"))).parser_name == "other"
    assert not path.exists()


def test_runtime_and_counter_remain_lazy_and_picklable(tmp_path, monkeypatch):
    from knowledge.ingestion.infrastructure.parsing import tokenization

    def unexpected(*args):
        raise AssertionError("construction must not load a model")

    monkeypatch.setattr(tokenization, "_load_tokenizer", unexpected)
    config = IngestionSettings(evidence_store_path=str(tmp_path / "evidence"))
    parser = LocalIngestionService._build_document_parser(config)
    restored = pickle.loads(pickle.dumps(parser))
    assert restored._document_store.root == tmp_path / "evidence"
    assert not restored._document_store.root.exists()


def test_counter_includes_special_tokens_and_rejects_over_budget_configuration(monkeypatch):
    from knowledge.ingestion.infrastructure.parsing import tokenization

    class Tokenizer:
        model_max_length = 5

        def encode(self, text, *, add_special_tokens, truncation, verbose):
            assert add_special_tokens and not truncation and not verbose
            return [0] * (len(text) + 2)

    monkeypatch.setattr(tokenization, "_load_tokenizer", lambda *_: Tokenizer())
    assert TokenizerTokenCounter("fake", 5)("字") == 3
    with pytest.raises(ValueError, match="超过Tokenizer窗口"):
        TokenizerTokenCounter("fake", 6)("字")


def test_evidence_configuration_is_owned_by_knowledge_settings(tmp_path):
    settings = KnowledgeSettings.from_env({"INGESTION_EVIDENCE_STORE_PATH": str(tmp_path / "raw")})
    assert settings.ingestion.evidence_store_path == str((tmp_path / "raw").resolve())


def test_real_local_pdf_survives_windows_spawn_and_worker_bridge(tmp_path):
    import fitz

    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        pdf.new_page().insert_text((50, 80), "Actual local PDF evidence " * 4, fontsize=6)
        pdf.save(path)
    parser = LocalIngestionService._build_document_parser(IngestionSettings(
        evidence_store_path=str(tmp_path / "evidence"),
        docling=DoclingSettings(parser_mode="local"),
    ))
    # 确定性计数避免普通回归下载Tokenizer；真实BGE计数另作显式集成验证。
    parser._processor = DocumentProcessor(count_tokens=len)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        _, _, documents, error, _, _ = pool.apply(_parse_one, ((str(path), "hash", str(tmp_path), parser),))
    assert error is None and documents
    metadata = documents[0].metadata.to_storage_dict()
    document = JsonDocumentStore(tmp_path / "evidence").load(metadata["document_id"])
    assert document.source_file == "report.pdf"
    assert JsonDocumentStore(tmp_path / "evidence").resolve_source_pdf(document.source_pdf).read_bytes() == path.read_bytes()
