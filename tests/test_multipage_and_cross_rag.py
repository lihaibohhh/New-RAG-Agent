from __future__ import annotations

import json
from dataclasses import replace

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from agent_tools.rag import _to_tool_payload
from knowledge.contracts import KnowledgeDocument, RetrievalResult, RetrievedChunk
from knowledge.rag.application import build_chunks
from knowledge.transport import (
    retrieval_result_from_payload,
    retrieval_result_to_payload,
)
from react_agent.agent.context_management.builder import build_finalization_context
from react_agent.agent.context_management.evidence import (
    merge_visible_evidence,
    merge_historical_evidence,
)
from react_agent.agent.context_management.contracts import EvidenceSnapshot
from react_agent.agent.context_management.projection import project_tool_content
from react_agent.agent.context_management.neighbors import expand_neighbor_context
from react_agent.agent.context_management.turn_memory import _rag_snapshots
from react_agent.agent.tool_flow import decode_retrieval_outcome, bound_tool_payload
from tests.test_chunk_lookup_and_neighbors import (
    dependencies,
    payload,
    state_with,
    stored,
    NAME,
)
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.contracts import CacheLookupResult
from tests.test_rag_evaluation_pipeline import _Vector, _Bm25, _PassReranker
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from react_agent.agent.workflow.graph import build_base_graph


def test_multipage_from_storage_through_transport_tool_and_memory():
    document = KnowledgeDocument(
        content="跨页事实" * 100,
        metadata={
            "chunk_id": "multi",
            "source_file": "report.pdf",
            "page": 34,
            "source_pages": "34,35",
            "doc_type": "text",
        },
    )
    result = RetrievalResult(
        query="问题", chunks=build_chunks([document], max_chars=800)
    )
    decoded = retrieval_result_from_payload(retrieval_result_to_payload(result))
    assert decoded.chunks[0].source_pages == (34, 35)
    tool_payload = _to_tool_payload(decoded, tool_name=NAME)
    assert "第 34—35 页" in tool_payload["data"]["results"][0]["content"]
    bounded = bound_tool_payload(json.dumps(tool_payload, ensure_ascii=False), 2000)
    assert decode_retrieval_outcome(bounded).evidence[0].source_pages == (34, 35)
    projected = project_tool_content(bounded, 700)
    # 模型视图用正文来源前缀承载页码，结构化溯源仍保留在原结果与账本中。
    projected_content = json.loads(projected)["data"]["results"][0]["content"]
    assert projected_content.startswith("[来源：report.pdf 第34、35页]")
    assert "跨页事实" in projected_content
    assert decode_retrieval_outcome(bounded).evidence[0].source_pages == (34, 35)
    message = ToolMessage(name=NAME, tool_call_id="call", content=bounded)
    visible, _ = merge_visible_evidence(
        [], [message], retrieval_tool_names=frozenset({NAME})
    )
    historical, _ = merge_historical_evidence(
        [], [message], retrieval_tool_names=frozenset({NAME})
    )
    assert visible[0]["source_pages"] == historical[0]["source_pages"] == [34, 35]
    snapshots, _ = _rag_snapshots(message, max_excerpt_chars=600)
    assert EvidenceSnapshot.from_state(snapshots[0].to_state()).source_pages == (34, 35)
    state = replace(
        state_with([]),
        messages=[HumanMessage(content="问题"), message],
        turn_evidence=visible,
    )
    config = dependencies(None).config
    context = build_finalization_context(
        state, config, system_prompt="system", directive=None
    )
    assert "[来源：report.pdf 第34、35页]" in str(context.as_list())
    assert state.turn_evidence[0]["source_pages"] == [34, 35]


def test_noncontiguous_page_label_does_not_invent_missing_page():
    result = RetrievalResult(
        query="q",
        chunks=(
            RetrievedChunk(
                content="正文",
                source_file="a.pdf",
                source_page=34,
                chunk_id="A",
                source_pages=(34, 36),
            ),
        ),
    )
    assert "第 34、36 页" in _to_tool_payload(result, tool_name=NAME)["data"]["results"][0]["content"]
    old = retrieval_result_from_payload(
        {"query": "q", "chunks": [{"chunk_id": "old", "source_page": 3}]}
    )
    assert old.chunks[0].source_page == 3 and old.chunks[0].source_pages == ()


def message(ids, call, query):
    data = payload(ids)
    data["query"] = query
    return ToolMessage(
        name=NAME, tool_call_id=call, content=json.dumps(data, ensure_ascii=False)
    )


@pytest.mark.asyncio
async def test_cross_rag_anchor_priority_and_neighbor_dedup_without_state_writes():
    corpus = {
        "A": stored("A", previous_chunk_id="P", next_chunk_id="B"),
        "B": stored("B", previous_chunk_id="A", next_chunk_id="N"),
        "P": stored("P", source_pages="1,2", next_chunk_id="A"),
        "N": stored("N", previous_chunk_id="B"),
    }

    async def reader(ids):
        return [corpus[x] for x in ids if x in corpus]

    state = replace(
        state_with([]),
        messages=[
            HumanMessage(content="q"),
            message(["A"], "one", "q1"),
            message(["A", "B"], "two", "q2"),
        ],
    )
    originals = [m.content for m in state.messages]
    expanded = await expand_neighbor_context(state, dependencies(reader))
    payloads = [
        json.loads(m.content) for m in expanded.messages if isinstance(m, ToolMessage)
    ]
    results = [item for data in payloads for item in data["data"]["results"]]
    assert len(results) == len({x["chunk_id"] for x in results}) == 4
    assert next(x for x in results if x["chunk_id"] == "B")["role"] == "anchor"
    assert next(x for x in results if x["chunk_id"] == "P")["source_pages"] == [1, 2]
    assert next(x for x in results if x["chunk_id"] == "A")["retrieval_queries"] == [
        "q1",
        "q2",
    ]
    for data in payloads:
        assert (
            data["meta"]["visible_results"]
            == data["meta"]["kept_results"]
            == data["meta"]["total_results"]
            == len(data["data"]["results"])
        )
    assert [m.content for m in state.messages] == originals


@pytest.mark.asyncio
async def test_duplicate_only_message_keeps_protocol_and_historical_turn_untouched():
    state = replace(
        state_with([]),
        messages=[
            HumanMessage(content="q"),
            message(["A"], "one", "q1"),
            message(["A"], "two", "q2"),
        ],
    )
    expanded = await expand_neighbor_context(state, dependencies(None))
    assert len(expanded.messages) == len(state.messages)
    assert expanded.messages[-1].tool_call_id == "two"
    last = json.loads(expanded.messages[-1].content)
    assert last["data"]["results"] == []
    assert last["meta"]["has_visible_content"] is False
    assert last["meta"]["deduplicated_references"] == [
        {"chunk_id": "A", "tool_call_id": "one"}
    ]
    historical = replace(
        state, messages=[*state.messages, HumanMessage(content="next")]
    )
    assert (
        await expand_neighbor_context(historical, dependencies(None))
    ).messages == historical.messages


@pytest.mark.asyncio
async def test_query_cache_writes_only_original_topk_and_accepts_short_hit():
    class Cache:
        documents = None
        writes = []

        async def get(self, query):
            return CacheLookupResult(documents=self.documents)

        async def set(self, query, documents, *, top_score):
            self.documents = list(documents)
            self.writes.append(list(documents))

    documents = [
        KnowledgeDocument(
            content=f"正文-{i}",
            metadata={
                "chunk_id": str(i),
                "source_file": "a.pdf",
                "page": 34,
                "source_pages": "34,35",
                "next_chunk_id": "not-a-hit",
            },
        )
        for i in range(5)
    ]
    cache = Cache()
    service = RetrievalApplicationService(
        cache=cache,
        vector_retriever=_Vector(documents),
        bm25_retriever=_Bm25(documents),
        reranker=_PassReranker(),
        rerank_top_n=5,
    )
    first = await service.search("q", top_k=2)
    assert len(cache.documents) == len(first.chunks) == 2
    assert [doc.metadata.chunk_id for doc in cache.documents] == [
        c.chunk_id for c in first.chunks
    ]
    cached = await service.search("q", top_k=2)
    assert cached.cache_hit and cached.chunks[0].source_pages == (34, 35)
    larger = await service.search("q", top_k=3)
    assert larger.cache_hit and len(larger.chunks) == len(cache.documents) == 2
    assert len(cache.writes) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_batches", [1, 2])
async def test_cross_rag_dedup_never_changes_checkpoint_topk(tool_batches):
    async def reader(ids):
        corpus = {
            "A": stored("A", next_chunk_id="N"),
            "N": stored("N", source_pages="2,3", previous_chunk_id="A"),
        }
        return [corpus[x] for x in ids if x in corpus]

    async def query(query: str) -> dict:
        """测试检索。"""
        return payload(["A"])

    tool = StructuredTool.from_function(coroutine=query, name=NAME)

    class Model:
        calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, config=None):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": f"call-{i}", "name": NAME, "args": {"query": f"q{i}"}}
                        for i in (1, 2)
                    ],
                )
            assert "邻居事实-N" in str(messages)
            tools = [m for m in messages if isinstance(m, ToolMessage)]
            if tools:
                inputs = [
                    json.loads(m.content.split("\n\n【本轮 RAG 证据索引")[0])
                    for m in tools
                ]
                assert [
                    x["chunk_id"] for p in inputs for x in p["data"]["results"]
                ].count("A") == 1
            else:
                records = [
                    json.loads(line)
                    for m in messages
                    if isinstance(m, HumanMessage)
                    for line in m.content.splitlines()
                    if line.startswith('{"kind":')
                ]
                evidence = [r for r in records if r["kind"] == "knowledge_retrieval"]
                assert sum(r["excerpt"].count("命中-A") for r in evidence) == 1
                assert any("[来源：report.pdf 第1页]" in r["excerpt"] for r in evidence)
                assert all("chunk_id" not in r for r in evidence)
            return AIMessage(content="完成")

    deps = dependencies(reader, Model(), (tool,), max_tool_batches=tool_batches)
    graph = build_base_graph().compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": f"cross-{tool_batches}"}}
    await graph.ainvoke(
        {"messages": [HumanMessage(content="q")]}, context=deps, config=config
    )
    saved = (await graph.aget_state(config)).values
    messages = [m for m in saved["messages"] if isinstance(m, ToolMessage)]
    assert len(messages) == 2
    assert all(
        [x["chunk_id"] for x in json.loads(m.content)["data"]["results"]] == ["A"]
        for m in messages
    )
    assert [x["chunk_id"] for x in saved["turn_evidence"]] == ["A"]
    assert [x["chunk_id"] for x in saved["conversation_evidence"]] == ["A"]
