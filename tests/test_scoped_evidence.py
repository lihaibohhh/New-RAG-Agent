"""范围召回与位置读取回归；仅使用临时库、假向量和本地ASGI。"""
from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace

import httpx
import pytest
from asgi_lifespan import LifespanManager

from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from agent_tools.rag import create_search_tools
from knowledge.client import HttpRagService
from knowledge.contracts import DocumentScope, KnowledgeDocument, KnowledgeValidationError
from knowledge.ingestion.document_processing.contracts import BlockInfo, RelatedContext, SourceRegion, TextBlock
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter
from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader
from knowledge.rag.scope import ScopeResolver
from knowledge.server import create_app
from knowledge.settings import KnowledgeServiceSettings
from react_agent.agent.context_management.neighbors import expand_neighbor_context
from react_agent.agent.tool_flow.execution import _normalized_query
from tests.test_chunk_lookup_and_neighbors import dependencies, state_with, stored
from tests.test_knowledge_server import FakeServices
from tests.test_page_evidence_loop import setup
from tests.test_vector_chunk_storage import fixture as vector_fixture


@pytest.fixture
def scoped_indexes(tmp_path, monkeypatch):
    import knowledge.ingestion.infrastructure.storage as storage

    monkeypatch.setattr(storage, "timer", lambda *a, **k: nullcontext())
    docs, store, _, _, vector = vector_fixture(tmp_path)
    updated = []
    for doc in docs:
        metadata = {**doc.metadata.to_dict(), "page": 8 if "乙" in doc.content else 9}
        if "甲" in doc.content:
            metadata.update(document_id="foreign", source_file="other.pdf")
        updated.append(KnowledgeDocument(doc.content, metadata=metadata, document_id=doc.document_id))
    store.write(updated, batch_label="scope", global_offset=0)
    store.finish_ingestion(success=True)
    vector._top_k = 1
    return store, vector, ScopeResolver(store)


@pytest.mark.asyncio
async def test_both_real_indexes_select_inside_scope_before_top_k(scoped_indexes):
    store, vector, resolver = scoped_indexes
    scope = await resolver.resolve(DocumentScope(source_file="fixture.pdf", page_start=8))
    assert scope.chunk_ids == ("chunk-乙",)
    assert vector.retrieve("测试")[0].metadata.chunk_id == "chunk-甲"
    assert store.search_lexical("HBM4", top_k=1)[0].metadata.chunk_id == "chunk-丙"
    assert vector.retrieve("测试", chunk_ids=scope.chunk_ids)[0].metadata.chunk_id == "chunk-乙"
    assert store.search_lexical("HBM4", top_k=1, chunk_ids=scope.chunk_ids)[0].metadata.chunk_id == "chunk-乙"
    assert vector.retrieve("测试", chunk_ids=()) == []
    assert store.search_lexical("HBM4", chunk_ids=()) == []
    await vector.close()


class NoCache:
    async def get(self, *args):
        raise AssertionError("scoped searches must not use the global cache")

    async def set(self, *args, **kwargs):
        raise AssertionError("scoped searches must not populate the global cache")


class Reranker:
    async def rerank(self, query, documents, *, top_n):
        return documents[:top_n], 1.0


@pytest.mark.asyncio
async def test_scoped_search_http_tool_and_empty_range(scoped_indexes):
    store, vector, resolver = scoped_indexes
    service = RetrievalApplicationService(cache=NoCache(), vector_retriever=vector,
        bm25_retriever=SQLiteBm25CandidateRetrieverAdapter(store=store), reranker=Reranker(),
        scope_resolver=resolver)
    services = FakeServices()
    services.rag.search = service.search
    app = create_app(runtime_factory=lambda: services, service_settings=KnowledgeServiceSettings(api_key="fake-key"))
    async with LifespanManager(app):
        client = HttpRagService(base_url="http://test", api_key="fake-key", transport=httpx.ASGITransport(app=app))
        try:
            _, tool = create_search_tools(retrieval_service=client, max_retries=0, timeout=5)
            result = await tool.ainvoke({"query": "HBM4", "source_file": "fixture.pdf", "page_start": 8, "strict_pages": True})
            if isinstance(result, str):
                result = json.loads(result)
            assert [r["chunk_id"] for r in result["data"]["results"]] == ["chunk-乙"]
            assert result["meta"]["scope"]["strict_pages"]
            empty = await client.search("HBM4", scope=DocumentScope(source_file="fixture.pdf", page_start=10))
            assert not empty.chunks and empty.candidates_count == 0
        finally:
            await client.close()
    await vector.close()


@pytest.mark.asyncio
async def test_position_page_catalog_table_figure_roundtrip_without_search(tmp_path):
    artifacts, document, chunks, _, _, _ = setup(tmp_path)
    resolver = ScopeResolver(chunks)
    pages = PageEvidenceReader(corpus=chunks, root=artifacts.root, scope_resolver=resolver)
    tables = TableEvidenceReader(corpus=chunks, root=artifacts.root, scope_resolver=resolver)
    # 原始页上保留长正文，保证真实续读而非只验证一个短返回。
    block = document.blocks[0]
    artifacts.save(replace(document, blocks=(replace(block, text=block.text * 160), *document.blocks[1:])))
    services = FakeServices()
    services.rag.read_page_evidence = pages.read_page
    services.rag.list_page_evidence = pages.list
    services.rag.read_table_evidence = tables.read
    services.rag.read_figure_evidence = pages.figure
    app = create_app(runtime_factory=lambda: services, service_settings=KnowledgeServiceSettings(api_key="fake-key"))
    async with LifespanManager(app):
        client = HttpRagService(base_url="http://test", api_key="fake-key", transport=httpx.ASGITransport(app=app))
        try:
            tool = create_evidence_tool(retrieval_service=client,
                vision_reader=FigureQuestionReader(FigureReaderConfig(enabled=True)), direct_images=True)
            result = await tool.ainvoke({"action": "page", "source_file": "report.pdf", "page_start": 1, "max_chars": 512})
            assert result["ok"]
            item = result["data"]["results"][0]
            anchor = item["anchor_chunk_id"]
            assert anchor.startswith("page_scope:") and item["next_offset"] == 512
            fragments, offset = [item["content"]], item["next_offset"]
            while offset is not None:
                part = await client.read_page_evidence(anchor, offset=offset, max_chars=512)
                fragments.append(part.content)
                offset = part.next_offset
            whole = await client.read_page_evidence(anchor, max_chars=16000)
            assert "".join(fragments) == whole.content
            assert "images_not_loaded" in whole.issues and "662.6" in whole.content
            catalog = await tool.ainvoke({"action": "list", "anchor_chunk_id": anchor})
            assert {i["block_id"] for i in catalog["data"]["items"]} == {"table", "residential", "house"}
            table = await tool.ainvoke({"action": "table", "anchor_chunk_id": anchor, "block_id": "table", "row_query": "2024"})
            assert table["ok"] and "662.6" in table["data"]["results"][0]["content"]
            image = await tool.ainvoke({"action": "figure", "anchor_chunk_id": anchor, "block_id": "residential", "query": "核对图题"})
            assert image["ok"] and image["data"]["image_reference"]["anchor_chunk_id"] == anchor
            bad = await tool.ainvoke({"action": "figure", "anchor_chunk_id": anchor, "block_id": "foreign", "query": "核对图题"})
            assert not bad["ok"]
            assert not services.rag.retrieval.calls
        finally:
            await client.close()
            await pages.close()


@pytest.mark.asyncio
async def test_scope_identity_ambiguity_and_cross_page_policy(tmp_path):
    _, _, chunks, _, _, _ = setup(tmp_path)
    chunks.write([KnowledgeDocument("跨页", document_id="span", metadata={
        "chunk_id": "span", "document_id": "doc", "source_file": "report.pdf", "source_pages": "1,2",
    })], batch_label="span", global_offset=0)
    chunks.finish_ingestion(success=True)
    resolver = ScopeResolver(chunks)
    soft = await resolver.resolve(DocumentScope(source_file="report.pdf", page_start=1))
    strict = await resolver.resolve(DocumentScope(source_file="report.pdf", page_start=1, strict_pages=True))
    assert "span" in soft.chunk_ids and "span" not in strict.chunk_ids
    chunks.write([KnowledgeDocument("其他", document_id="other", metadata={
        "chunk_id": "other", "document_id": "other-doc", "source_file": "other/report.pdf", "page": 1,
    })], batch_label="other", global_offset=0)
    chunks.finish_ingestion(success=True)
    with pytest.raises(KnowledgeValidationError, match="不明确"):
        await resolver.resolve(DocumentScope(source_file="report.pdf", page_start=1))
    assert (await resolver.resolve(DocumentScope(document_id="doc", page_start=1))).document_id == "doc"


@pytest.mark.asyncio
async def test_soft_neighbors_can_cross_page_but_strict_neighbors_cannot():
    corpus = {"A": stored("A", page=2, next_chunk_id="B", previous_chunk_id="C"),
              "B": stored("B", page=3, previous_chunk_id="A", next_chunk_id="C"),
              "C": stored("C", source="foreign.pdf", document_id="foreign", next_chunk_id="A")}

    async def reader(ids):
        return [corpus[i] for i in ids if i in corpus]

    state = state_with(["A"])
    payload = json.loads(state.messages[-1].content)
    payload["meta"]["scope"] = {"strict_pages": False, "page_start": 2, "page_end": 2}
    state.messages[-1].content = json.dumps(payload)
    expanded = await expand_neighbor_context(state, dependencies(reader))
    assert "B" in [i["chunk_id"] for i in json.loads(expanded.messages[-1].content)["data"]["results"]]
    assert "foreign.pdf" not in expanded.messages[-1].content
    payload["meta"]["scope"]["strict_pages"] = True
    state.messages[-1].content = json.dumps(payload)
    strict = await expand_neighbor_context(state, dependencies(reader))
    assert [i["chunk_id"] for i in json.loads(strict.messages[-1].content)["data"]["results"]] == ["A"]


def test_scope_and_offset_participate_in_duplicate_detection():
    base = {"name": "search_document_knowledge", "args": {"query": "政策", "source_file": "a.pdf", "page_start": 1}}
    other = {**base, "args": {**base["args"], "page_start": 2}}
    assert _normalized_query(base) != _normalized_query(other)
    read = {"name": "read_internal_evidence", "args": {"action": "page", "source_file": "a.pdf", "page_start": 1}}
    assert _normalized_query(read) != _normalized_query({**read, "args": {**read["args"], "offset": 512}})
    assert _normalized_query(base) == _normalized_query({**base, "args": {**base["args"], "page_end": 1, "strict_pages": False}})


@pytest.mark.asyncio
async def test_strict_catalog_and_image_context_do_not_leak_other_page(tmp_path):
    artifacts, document, chunks, _, _, _ = setup(tmp_path)
    outside = TextBlock(BlockInfo("outside-title", "doc", (SourceRegion(2, (0.1, 0.1, 0.5, 0.2)),), role="caption"), "其他页标题")
    blocks = tuple(replace(block, context=RelatedContext(title_ids=("outside-title",)))
                   if block.info.block_id == "residential" else block for block in document.blocks)
    artifacts.save(replace(document, blocks=(*blocks, outside)))
    pages = PageEvidenceReader(corpus=chunks, root=artifacts.root, scope_resolver=ScopeResolver(chunks))
    try:
        soft = DocumentScope(source_file="report.pdf", page_start=1).anchor_id()
        strict = DocumentScope(source_file="report.pdf", page_start=1, strict_pages=True).anchor_id()
        assert "其他页标题" in (await pages.figure(soft, "residential")).context
        assert "其他页标题" not in (await pages.figure(strict, "residential")).context
        assert next(item for item in await pages.list(strict) if item.block_id == "residential").title == ""
    finally:
        await pages.close()


def test_page_budget_does_not_skip_unshown_characters():
    from react_agent.agent.context_management.projection import _project_retrieval_payload
    from react_agent.agent.tool_flow.execution import bound_retrieval_payload

    payload = {"ok": True, "tool": "read_internal_evidence", "query": "", "data": {"results": [{
        "chunk_id": "page_evidence_x", "anchor_chunk_id": "page_scope:x", "source": "a.pdf", "page": 1,
        "content": "正文" * 2000, "supplement_kind": "page", "offset": 512, "next_offset": 4512,
    }], "has_relevant_content": True}, "meta": {"result_kind": "knowledge_retrieval"}}
    for rendered in (bound_retrieval_payload(json.loads(json.dumps(payload)), 1200), _project_retrieval_payload(payload, 1200)):
        item = json.loads(rendered)["data"]["results"][0]
        assert item["next_offset"] == 512
        assert "正文" not in item["content"] or "预算" in item["content"]


@pytest.mark.parametrize("values", [dict(), {"source_file": "a", "page_start": 0},
    {"source_file": "a", "page_end": 2}, {"source_file": "a", "page_start": 3, "page_end": 2}])
def test_invalid_scope_is_rejected(values):
    with pytest.raises(KnowledgeValidationError):
        DocumentScope(**values)
