from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from asgi_lifespan import LifespanManager

from knowledge.client import HttpRagService
from knowledge.contracts import KnowledgeDocument, KnowledgeValidationError, StoredChunk
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import AgentDependencies, ToolCapability
from react_agent.agent.contracts.state import State
from react_agent.agent.context_management.neighbors import expand_neighbor_context
from react_agent.agent.workflow.graph import build_base_graph
from tests.test_knowledge_server import FakeServices
from knowledge.server import create_app
from knowledge.settings import KnowledgeServiceSettings


NAME = "query_internal_knowledge"
CAPABILITIES = {NAME: frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL})}


def stored(identifier, source="report.pdf", kind="text", **extra):
    return StoredChunk(
        chunk_id=identifier,
        content=f"邻居事实-{identifier}",
        metadata={
            "source_file": source,
            "page": 2,
            "doc_type": kind,
            "document_id": "report",
            "section_id": "root:report",
            "adjacency_version": 3,
            "quality_state": "usable",
            **extra,
        },
    )


def payload(identifiers):
    return {
        "ok": True,
        "tool": NAME,
        "query": "问题",
        "data": {
            "results": [
                {
                    "chunk_id": identifier,
                    "source": "report.pdf",
                    "page": 1,
                    "content": f"命中-{identifier}",
                }
                for identifier in identifiers
            ]
        },
        "meta": {"result_kind": "knowledge_retrieval", "cache_hit": True},
    }


def state_with(identifiers):
    return State(
        messages=[
            HumanMessage(content="问题"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call", "name": NAME, "args": {"query": "问题"}},
                ],
            ),
            ToolMessage(
                name=NAME,
                tool_call_id="call",
                content=json.dumps(payload(identifiers), ensure_ascii=False),
            ),
        ]
    )


def dependencies(reader, model=None, tools=None, **config):
    return AgentDependencies(
        config=AgentContext(**config),
        model_provider=lambda: model,
        tools=tools or (SimpleNamespace(name=NAME),),
        tool_capabilities=CAPABILITIES,
        chunk_reader=reader,
    )


@pytest.mark.asyncio
async def test_lookup_reuses_authenticated_paging_route_and_client(tmp_path):
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    store.write(
        [
            KnowledgeDocument(
                content="完整正文" * 1000,
                metadata={
                    "chunk_id": identifier,
                    "source_file": "report.pdf",
                    "page": 1,
                },
            )
            for identifier in ("A", "B")
        ],
        batch_label="test",
        global_offset=0,
    )
    store.finish_ingestion(success=True)
    services = FakeServices()

    async def lookup(ids):
        return tuple(await store.get_chunks_by_ids(ids))

    services.rag.get_chunks_by_ids = lookup
    app = create_app(
        runtime_factory=lambda: services,
        service_settings=KnowledgeServiceSettings(api_key="test-key"),
    )
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            assert (
                await http.get("/api/v1/admin/chunks", params={"chunk_ids": "A"})
            ).status_code == 401
            params = [("chunk_ids", x) for x in ("B", "missing", "A", "B")]
            response = await http.get(
                "/api/v1/admin/chunks", params=params, headers={"X-Knowledge-Service-Key": "test-key"}
            )
            assert response.status_code == 200
            body = response.json()
            assert [x["chunk_id"] for x in body["items"]] == ["B", "A"]
            assert body["missing_chunk_ids"] == ["missing"]
            assert body["has_more"] is False
            for invalid in ({"chunk_ids": ""}, {"chunk_ids": "A", "offset": 1}):
                invalid_response = await http.get(
                    "/api/v1/admin/chunks", params=invalid,
                    headers={"X-Knowledge-Service-Key": "test-key"},
                )
                assert invalid_response.status_code == 400
        client = HttpRagService(base_url="http://test", api_key="test-key", transport=transport)
        try:
            items = await client.get_chunks_by_ids(["B", "A", "B", "missing"])
            assert [x.chunk_id for x in items] == ["B", "A"]
            assert len(items[0].content) == 4000
            assert await client.get_chunks_by_ids([]) == ()
            with pytest.raises(KnowledgeValidationError):
                await client.get_chunks_by_ids([""])
            with pytest.raises(KnowledgeValidationError):
                await client.get_chunks_by_ids(["A"] * 101)
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_neighbor_dedup_limit_and_anchor_only_persistence():
    identifiers = ["A", "B", "C", "D", "E"]
    corpus = {
        key: stored(key, previous_chunk_id=f"{key}-p", next_chunk_id=f"{key}-n")
        for key in identifiers
    }
    corpus["A"] = stored("A", previous_chunk_id="B", next_chunk_id="shared")
    corpus["B"] = stored("B", previous_chunk_id="shared", next_chunk_id="missing")
    for key in ("shared", "C-p", "C-n", "D-p", "D-n", "E-p", "E-n"):
        anchor = "A" if key == "shared" else key.split("-")[0]
        backlink = "previous_chunk_id" if key == "shared" or key.endswith("-n") else "next_chunk_id"
        corpus[key] = stored(key, **{backlink: anchor})
    calls = []

    async def reader(ids):
        calls.append(ids)
        return [corpus[x] for x in ids if x in corpus]

    original = state_with(identifiers)
    before = original.messages[-1].content
    expanded = await expand_neighbor_context(original, dependencies(reader))
    results = json.loads(expanded.messages[-1].content)["data"]["results"]
    ids = [x["chunk_id"] for x in results]
    assert len(ids) == len(set(ids)) == 11
    assert ids.count("shared") == 1
    assert sum(x["role"] == "anchor" for x in results) == 5
    assert len(calls) == 2 and calls[1].count("shared") == 1
    assert original.messages[-1].content == before
    assert json.loads(expanded.messages[-1].content)["meta"]["cache_hit"] is True


@pytest.mark.asyncio
async def test_invalid_neighbors_and_failures_keep_anchors():
    corpus = {
        "A": stored("A", previous_chunk_id="bad", next_chunk_id="table"),
        "bad": stored("bad", source="other.pdf"),
        "table": stored("table", kind="table"),
    }

    async def reader(ids):
        return [corpus[x] for x in ids if x in corpus]

    state = state_with(["A"])
    assert (
        await expand_neighbor_context(state, dependencies(reader))
    ).messages == state.messages

    async def failing(ids):
        raise TimeoutError()

    assert (
        await expand_neighbor_context(state, dependencies(failing))
    ).messages == state.messages
    historical = replace(
        state,
        messages=[
            *state.messages,
            AIMessage(content="完成"),
            HumanMessage(content="新问题"),
        ],
    )
    assert (
        await expand_neighbor_context(historical, dependencies(failing))
    ).messages == historical.messages


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_batches", [1, 2])
async def test_model_and_finalizer_see_neighbors_but_checkpoint_keeps_topk(
    tool_batches,
):
    corpus = {"A": stored("A", next_chunk_id="N"), "N": stored("N", previous_chunk_id="A")}

    async def reader(ids):
        return [corpus[x] for x in ids if x in corpus]

    async def query(query: str) -> dict:
        """假知识查询。"""
        return payload(["A"])

    tool = StructuredTool.from_function(coroutine=query, name=NAME)

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, config=None):
            text = str(messages)
            if "邻居事实-N" in text:
                return AIMessage(content="完成")
            return AIMessage(
                content="",
                tool_calls=[{"id": "call", "name": NAME, "args": {"query": "问题"}}],
            )

    deps = dependencies(reader, Model(), (tool,), max_tool_batches=tool_batches)
    graph = build_base_graph().compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": f"test-{tool_batches}"}}
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="问题")]}, context=deps, config=config
    )
    assert result["messages"][-1].content == "完成"
    persisted = (await graph.aget_state(config)).values
    tool_message = next(m for m in persisted["messages"] if isinstance(m, ToolMessage))
    assert [
        x["chunk_id"] for x in json.loads(tool_message.content)["data"]["results"]
    ] == ["A"]
    assert [x["chunk_id"] for x in persisted["turn_evidence"]] == ["A"]
    assert [x["chunk_id"] for x in persisted["conversation_evidence"]] == ["A"]
    assert persisted["tool_run_count"] == 1
