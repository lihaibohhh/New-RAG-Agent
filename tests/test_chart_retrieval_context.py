"""图表主题、唯一题注回读及过滤/来源/预算边界的离线回归。"""

from dataclasses import replace
import json

import pytest

from knowledge.contracts import KnowledgeDocument
from knowledge.ingestion.document_processing import (
    AssetRef, BlockInfo, DocumentProcessor, FigureBlock, JsonDocumentStore, OcrSpan,
    ParsedDocument, RelatedContext, SourceRegion, TableBlock, TableCell, TextBlock,
    to_parse_result,
)
from knowledge.ingestion.quality import assess_processing_quality
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.contracts import CacheLookupResult
from knowledge.rag.infrastructure.corpus import TitleEvidenceResolver


def info(identifier, box, *, page=1, role="body"):
    return BlockInfo(identifier, "report", (SourceRegion(page, box),), role=role)


def sample():
    return ParsedDocument("report", "行业/行业研究.pdf", "fake", (
        TextBlock(info("company", (.05, .05, .95, .09), role="heading"), "示例公司：业务与经营数据"),
        TextBlock(info("caption", (.55, .30, .93, .33), role="heading"), "2024年各地区经营指标"),
        TableBlock(info("table", (.52, .36, .95, .75)), 3, 2, (
            TableCell(0, 1, 0, 1, "地区", column_header=True),
            TableCell(0, 1, 1, 2, "利润（万元）", column_header=True),
            TableCell(1, 2, 0, 1, "甲区"), TableCell(1, 2, 1, 2, "38.58"),
            TableCell(2, 3, 0, 1, "乙区"), TableCell(2, 3, 1, 2, "62.6"),
        )),
    ), page_count=2)


def test_table_theme_is_original_same_page_text_and_survives_roundtrip(tmp_path):
    original = sample()
    processor = DocumentProcessor(count_tokens=len, max_tokens=260)
    result = processor.process(original)
    table = result.document.blocks[-1]
    assert table.context.title_ids == ("caption",)
    assert table.context.text_ids == ("company",)
    assert set(table.context.layout_ids) == {"caption", "company"}
    assert table.info.quality_state == "uncertain"
    assert original.blocks[-1].context == RelatedContext()
    assert original.blocks[-1].cells == table.cells
    rows = [u for u in result.units if u.purpose == "table_rows"]
    assert rows and all("2024年各地区经营指标" in u.content and "示例公司" in u.content for u in rows)
    assert all(len(u.content) <= 260 and "待核验" in u.content for u in rows)
    assert processor.process(result.document).units == result.units
    store = JsonDocumentStore(tmp_path)
    store.save(result.document)
    assert store.load("report") == result.document


@pytest.mark.parametrize("kind", ["other_page", "ambiguous", "native", "excluded"])
def test_table_caption_abstains_or_preserves_native_owner(kind):
    document = sample()
    company, caption, table = document.blocks
    if kind == "other_page":
        caption = replace(caption, info=replace(caption.info, regions=(SourceRegion(2, (.55, .30, .93, .33)),)))
    elif kind == "native":
        table = replace(table, context=RelatedContext(title_ids=("company",)))
    elif kind == "excluded":
        table = replace(table, info=replace(table.info, quality_state="excluded"))
    blocks = (company, caption, table)
    if kind == "ambiguous":
        blocks += (replace(table, info=replace(table.info, block_id="other")),)
    result = DocumentProcessor(count_tokens=len).process(replace(document, blocks=blocks))
    actual = next(b for b in result.document.blocks if b.info.block_id == "table")
    assert "caption" not in actual.context.title_ids
    if kind == "native":
        assert actual.context.title_ids == ("company",)


def test_each_long_figure_piece_keeps_title_within_budget():
    title = TextBlock(info("title", (.1, .25, .8, .28), role="caption"), "季度经营变化")
    figure = FigureBlock(info("figure", (.1, .3, .8, .8)),
                         AssetRef("image", "assets/image.png", "image/png"),
                         (OcrSpan("日期刻度" * 100),), RelatedContext(title_ids=("title",)))
    document = ParsedDocument("report", "行业报告.pdf", "fake", (title, figure), page_count=1)
    units = [u for u in DocumentProcessor(count_tokens=len, max_tokens=140).process(document).units
             if u.purpose == "figure"]
    assert len(units) > 1
    assert all("季度经营变化" in u.content and len(u.content) <= 140 for u in units)


@pytest.mark.parametrize("layout", [False, True])
def test_table_theme_yields_budget_to_previously_indexable_data_rows(layout):
    title = TextBlock(info("title", (.1, .25, .8, .28), role="caption"), "季度经营变化")
    cells = (TableCell(0, 1, 0, 1, "指标", column_header=True),
             TableCell(1, 2, 0, 1, "经营原始数据" * 12))
    table = TableBlock(info("table", (.1, .3, .8, .8)), 2, 1, cells,
                       context=RelatedContext(title_ids=("title",), layout_ids=("title",) if layout else ()))
    document = ParsedDocument("report", "行业报告.pdf", "fake", (title, table), page_count=1)
    result = DocumentProcessor(count_tokens=len, max_tokens=100).process(document)
    rows = [u for u in result.units if u.purpose == "table_rows"]
    assert len(rows) == 1 and cells[1].text in rows[0].content
    assert "表头" in rows[0].content and len(rows[0].content) <= 100
    assert any(i.code == "table_theme_shortened" for i in result.issues)
    assert not any(i.code == "table_row_not_indexed" for i in result.issues)
    assert assess_processing_quality(result).accepted
    if layout:
        assert result.document.blocks[-1].info.quality_state == "uncertain"
        assert "关系未确认" not in rows[0].content


def test_structure_warning_remains_required_when_context_also_is_uncertain():
    document = sample()
    table = document.blocks[-1]
    table = replace(table, info=replace(table.info, quality_state="uncertain",
                    quality_reasons=("table_context_layout", "table_alignment_repaired")))
    result = DocumentProcessor(count_tokens=len).process(replace(document, blocks=(*document.blocks[:-1], table)))
    assert all("关系未确认" in u.content for u in result.units if u.purpose.startswith("table_"))
    assert assess_processing_quality(result).accepted
    units = tuple(replace(u, content="警告丢失") if u.purpose.startswith("table_") else u for u in result.units)
    assert not assess_processing_quality(replace(result, units=units)).accepted


def test_title_links_only_cover_a_unique_owner_and_not_shared_section():
    result = DocumentProcessor(count_tokens=len).process(sample())
    chunks = to_parse_result(result).chunks
    caption = next(c for c in chunks if json.loads(c.metadata["block_ids_json"]) == ["caption"])
    company = next(c for c in chunks if json.loads(c.metadata["block_ids_json"]) == ["company"])
    assert caption.metadata["linked_evidence_block_id"] == "table"
    ids = json.loads(caption.metadata["linked_evidence_chunk_ids_json"])
    assert ids and all(next(c for c in chunks if c.chunk_id == i).metadata["entry_role"] == "table_rows" for i in ids)
    assert "linked_evidence_version" not in company.metadata


def doc(identifier, *, kind="text", content="标题", **extra):
    metadata = {"chunk_id": identifier, "source_file": "report.pdf", "source_page": 1,
                "source_pages": [1], "doc_type": kind, "document_id": "report",
                "block_ids_json": json.dumps(["caption"] if kind == "text" else ["table"]), **extra}
    return KnowledgeDocument(content, metadata=metadata)


def linked_documents():
    anchor = doc("title", linked_evidence_version=1, linked_evidence_block_id="table",
                 linked_evidence_chunk_ids_json=json.dumps(["old", "current"]))
    old = doc("old", kind="table", content="表头 年份 SAIDI\n[行1:2] 2023 366.6",
              context_title_ids_json=json.dumps(["caption"]))
    current = doc("current", kind="table", content="表头 年份 SAIDI\n[行2:3] 2024 662.6",
                  context_title_ids_json=json.dumps(["caption"]), quality_state="uncertain")
    return anchor, old, current


class Store:
    def __init__(self, documents):
        self.documents = {d.metadata.chunk_id: d for d in documents}
        self.requests = []

    def get_documents_by_ids(self, identifiers):
        self.requests.append(identifiers)
        return [self.documents[i] for i in identifiers if i in self.documents]


@pytest.mark.asyncio
async def test_title_resolves_to_relevant_original_row_and_preserves_citation():
    anchor, old, current = linked_documents()
    result = await TitleEvidenceResolver(store=Store([old, current])).resolve("2024年SAIDI", [anchor], top_k=1)
    assert result[0].metadata.chunk_id == "current" and "662.6" in result[0].content
    assert result[0].metadata.source_page == 1
    assert result[0].metadata["quality_state"] == "uncertain"
    assert result[0].metadata["evidence_anchor_chunk_id"] == "title"
    assert anchor.metadata.chunk_id == "title"


@pytest.mark.parametrize("invalid", ["document", "source", "page", "backlink", "owner", "excluded", "filter"])
@pytest.mark.asyncio
async def test_title_resolution_cannot_escape_filters_source_or_quarantine(invalid):
    anchor, _, current = linked_documents()
    metadata = current.metadata.to_dict()
    changes = {"document": {"document_id": "another"}, "source": {"source_file": "other.pdf"},
               "page": {"source_page": 2, "source_pages": [2]},
               "backlink": {"context_title_ids_json": '["other-caption"]'},
               "owner": {"block_ids_json": '["another-table"]'},
               "excluded": {"quality_state": "excluded"}}
    metadata.update(changes.get(invalid, {}))
    candidate = KnowledgeDocument(current.content, metadata=metadata)
    filters = {"doc_type": "text"} if invalid == "filter" else None
    result = await TitleEvidenceResolver(store=Store([candidate])).resolve("2024", [anchor], top_k=1, filters=filters)
    assert result == [anchor]


@pytest.mark.asyncio
async def test_title_resolution_is_bounded_and_missing_ids_fall_back():
    anchor, _, _ = linked_documents()
    store = Store([])
    resolver = TitleEvidenceResolver(store=store)
    assert await resolver.resolve("问题", [anchor], top_k=1) == [anchor]
    bad = doc("bad", linked_evidence_version=1, linked_evidence_block_id="table",
              linked_evidence_chunk_ids_json=json.dumps([str(i) for i in range(33)]))
    store.requests.clear()
    assert await resolver.resolve("问题", [bad], top_k=1) == [bad]
    assert not store.requests


@pytest.mark.asyncio
async def test_duplicate_figure_representations_do_not_consume_all_result_slots():
    anchor, old, current = linked_documents()
    old = KnowledgeDocument(old.content, metadata={**old.metadata.to_dict(), "doc_type": "image"})
    current = KnowledgeDocument(current.content, metadata={**current.metadata.to_dict(), "doc_type": "image"})
    unrelated = doc("other", content="另一条正文", block_ids_json='["other-text"]')
    result = await TitleEvidenceResolver(store=Store([old, current])).resolve(
        "2024年SAIDI", [anchor, old, current, unrelated], top_k=2,
    )
    assert [d.metadata.chunk_id for d in result] == ["current", "other"]


def test_layout_context_rejects_cross_page_and_legacy_json_remains_readable(tmp_path):
    document = sample()
    company, caption, table = document.blocks
    foreign = replace(caption, info=replace(caption.info, regions=(SourceRegion(2, (.5, .3, .9, .33)),)))
    table = replace(table, context=RelatedContext(title_ids=("caption",), layout_ids=("caption",)))
    with pytest.raises(ValueError, match="同页"):
        replace(document, blocks=(company, foreign, table)).validate()
    store = JsonDocumentStore(tmp_path)
    store.save(document)
    path = next((store.root / "documents").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    for block in data["blocks"]:
        if "context" in block:
            block["context"].pop("layout_ids")
    path.write_text(json.dumps(data), encoding="utf-8")
    assert store.load("report").blocks == document.blocks


@pytest.mark.asyncio
async def test_search_and_trace_share_resolution_and_cache_keeps_original_evidence():
    anchor, old, current = linked_documents()

    class Cache:
        saved = None

        async def get(self, query):
            return CacheLookupResult(documents=self.saved)

        async def set(self, query, documents, **kwargs):
            self.saved = documents

    class Retriever:
        def prepare(self):
            return True

        def retrieve(self, query):
            return [anchor]

    class Reranker:
        async def rerank(self, query, documents, *, top_n):
            return documents[:top_n], .9

    cache = Cache()
    service = RetrievalApplicationService(
        cache=cache, bm25_retriever=Retriever(), vector_retriever=Retriever(), reranker=Reranker(),
        title_evidence_resolver=TitleEvidenceResolver(store=Store([old, current])),
    )
    result = await service.search("2024年SAIDI", top_k=1)
    trace = await service.evaluation_search("2024年SAIDI", top_k=1)
    cached = await service.search("2024年SAIDI", top_k=1)
    assert result.chunks[0].chunk_id == trace.chunks[0].chunk_id == cached.chunks[0].chunk_id == "current"
    assert trace.stages["before_title_evidence"][0].chunk_id == "title"
    assert trace.stages["reranked"][0].chunk_id == "title"
    assert trace.stages["final"][0].chunk_id == "current"
    assert cached.cache_hit
