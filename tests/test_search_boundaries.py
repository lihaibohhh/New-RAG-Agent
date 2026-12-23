"""双搜索入口、显式范围执行及证据读取的离线回归。"""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph

from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from agent_tools.contracts.table_evidence import table_evidence_item
from agent_tools.rag import create_search_tools
from knowledge.contracts import DocumentScope, KnowledgeValidationError, RetrievalResult, StoredChunk, TableEvidence
from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import AgentDependencies, ToolCapability
from react_agent.agent.contracts.state import State
from react_agent.agent.service import AgentService
from react_agent.agent.tool_flow import count_attempted_tool_calls_in_current_turn
from react_agent.agent.tool_flow.execution import _apply_tool_call_budgets, execute_dynamic_tools
from react_agent.agent.workflow.graph import build_base_graph


class FakeRag:
    def __init__(self):
        self.searches = []
        self.reads = []

    async def search(self, query, **kwargs):
        self.searches.append((query, kwargs))
        return RetrievalResult(query=query)

    async def list_page_evidence(self, anchor):
        self.reads.append(anchor)
        return ()


def dependencies(service, **kwargs):
    searches = create_search_tools(retrieval_service=service, max_retries=0, timeout=5)
    evidence = create_evidence_tool(
        retrieval_service=service, vision_reader=FigureQuestionReader(FigureReaderConfig()),
    )
    return AgentDependencies(
        config=AgentContext(), model_provider=lambda: None, tools=(*searches, evidence),
        tool_capabilities={
            **{t.name: frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL}) for t in searches},
            evidence.name: frozenset({ToolCapability.EVIDENCE_READING}),
        }, **kwargs,
    )


def call(name, args, identifier="call"):
    return {"name": name, "args": args, "id": identifier}


async def execute(service, calls, *, scope=None, **kwargs):
    state = State(
        messages=[HumanMessage(content="问题"), AIMessage(id="assistant", content="", tool_calls=calls)],
        retrieval_scope=asdict(scope) if scope else None,
    )
    deps = dependencies(service, **kwargs)

    async def tools_node(current, config):
        return await execute_dynamic_tools(current, config, deps)

    builder = StateGraph(State)
    builder.add_node("execute", tools_node)
    builder.add_edge("__start__", "execute")
    builder.add_edge("execute", "__end__")
    output = await builder.compile().ainvoke({"messages": state.messages, "retrieval_scope": state.retrieval_scope})
    # 原 AI 消息由相同 ID 替换，随后每个调用只保留一个工具应答。
    result = {**output, "messages": output["messages"][1:]}
    payloads = {m.tool_call_id: json.loads(m.content) for m in result["messages"] if isinstance(m, ToolMessage)}
    return state, result, payloads


@pytest.mark.asyncio
async def test_two_search_schemas_share_service_and_never_fallback():
    service = FakeRag()
    global_search, scoped = create_search_tools(retrieval_service=service, max_retries=0, timeout=5)
    assert set(global_search.args) == {"query"}
    assert set(scoped.args) == {"query", "source_file", "document_id", "page_start", "page_end", "strict_pages"}
    bad = json.loads(await scoped.ainvoke({"query": "政策"}))
    assert not bad["ok"] and bad["error"]["code"] == "BAD_INPUT" and not service.searches
    first = json.loads(await global_search.ainvoke({"query": " 政策 "}))
    second = json.loads(await scoped.ainvoke({"query": "政策", "source_file": "a.pdf", "page_start": 3}))
    assert first["tool"] == global_search.name and second["tool"] == scoped.name
    assert service.searches == [("政策", {"top_k": 3}), ("政策", {
        "top_k": 3, "scope": DocumentScope(source_file="a.pdf", page_start=3),
    })]
    assert not second["data"]["has_relevant_content"]
    assert second["meta"]["scope"]["page_end"] == 3


@pytest.mark.asyncio
async def test_scoped_service_validation_is_bad_input():
    class Missing(FakeRag):
        async def search(self, query, **kwargs):
            raise KnowledgeValidationError("文档定位不明确")

    _, scoped = create_search_tools(retrieval_service=Missing(), max_retries=0, timeout=5)
    result = json.loads(await scoped.ainvoke({"query": "政策", "source_file": "a.pdf"}))
    assert result["error"]["code"] == "BAD_INPUT"


@pytest.mark.asyncio
async def test_scope_injection_blocking_and_effective_arguments_are_recorded():
    service = FakeRag()
    scope = DocumentScope(source_file="行业/a.pdf", page_start=3, page_end=5, strict_pages=True)
    state, result, payloads = await execute(service, [
        call("search_knowledge_base", {"query": "政策"}, "global"),
        call("search_document_knowledge", {"query": "政策"}, "scoped"),
        call("search_document_knowledge", {"query": "政策", "page_start": 2}, "wide"),
        call("read_internal_evidence", {"action": "list", "page_start": 4}, "read"),
    ], scope=scope)
    assert service.searches[0][1]["scope"] == scope and len(service.searches) == 1
    assert DocumentScope.from_anchor(service.reads[0]) == DocumentScope(
        source_file="行业/a.pdf", page_start=4, strict_pages=True,
    )
    for identifier in ("global", "wide"):
        assert payloads[identifier]["error"]["code"] == "SCOPE_VIOLATION"
        assert payloads[identifier]["meta"]["executed"] is False
    assert payloads["scoped"]["ok"] and payloads["read"]["ok"]
    effective = result["messages"][0]
    assert isinstance(effective, AIMessage) and effective.id == "assistant"
    assert next(c for c in effective.tool_calls if c["id"] == "scoped")["args"]["source_file"] == "行业/a.pdf"
    assert count_attempted_tool_calls_in_current_turn([*state.messages[:-1], *result["messages"]]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    {"source_file": "other.pdf", "page_start": 3},
    {"anchor_chunk_id": DocumentScope(source_file="other.pdf", page_start=3).anchor_id()},
    {"anchor_chunk_id": DocumentScope(source_file="a.pdf", page_start=6).anchor_id()},
    {"anchor_chunk_id": "foreign"},
    {"anchor_chunk_id": "missing"},
])
async def test_evidence_cannot_bypass_scope_via_position_or_anchor(args):
    service = FakeRag()

    async def reader(ids):
        return [StoredChunk("foreign", "", {"source_file": "other.pdf", "document_id": "other", "page": 3})]

    _, _, payloads = await execute(service, [call("read_internal_evidence", args)],
        scope=DocumentScope(source_file="a.pdf", page_start=3, page_end=5), chunk_reader=reader)
    assert payloads["call"]["error"]["code"] == "SCOPE_VIOLATION"
    assert not service.reads and not service.searches


@pytest.mark.asyncio
async def test_strict_pages_cannot_be_disabled_and_anchor_failures_do_not_execute():
    service = FakeRag()

    async def reader(ids):
        return [StoredChunk("span", "", {"source_file": "a.pdf", "source_pages": [3, 4]})]

    _, _, payloads = await execute(service, [call("read_internal_evidence", {
        "anchor_chunk_id": "span", "strict_pages": False,
    })], scope=DocumentScope(source_file="a.pdf", page_start=3, strict_pages=True), chunk_reader=reader)
    assert not payloads["call"]["ok"] and not service.reads
    _, _, payloads = await execute(service, [call("read_internal_evidence", {"anchor_chunk_id": "span"})],
        scope=DocumentScope(source_file="a.pdf", page_start=3), chunk_reader=reader)
    assert payloads["call"]["ok"] and service.reads == ["span"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["table", "figure"])
async def test_missing_block_id_is_an_error_instead_of_silent_catalog(action):
    service = FakeRag()
    tool = dependencies(service).tools[-1]
    result = await tool.ainvoke({"anchor_chunk_id": "anchor", "action": action})
    assert not result["ok"] and result["error"]["code"] == "BAD_INPUT"
    assert not service.reads


def test_two_searches_share_one_budget():
    deps = dependencies(FakeRag())
    allowed, blocked = _apply_tool_call_budgets([
        call("search_knowledge_base", {"query": "政策"}, "first"),
        call("search_document_knowledge", {"query": "政策", "source_file": "a.pdf"}, "second"),
    ], messages=[], attempted_rag=0, attempted_search=0, attempted_total=0,
        config=AgentContext(rag_call_limit=1, rag_soft_call_limit=1),
        retrieval_tool_names=deps.tool_names_for(ToolCapability.KNOWLEDGE_RETRIEVAL), search_tool_names=frozenset())
    assert len(allowed) == 1 and blocked[0][1] == "RAG_CALL_BUDGET_EXHAUSTED"


@pytest.mark.asyncio
async def test_checkpoint_keeps_effective_scope_but_next_turn_does_not_inherit_it():
    service = FakeRag()

    class Model:
        prompts = []
        rounds = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            self.prompts.append(str(messages))
            self.rounds += 1
            if self.rounds <= 2:
                return AIMessage(content="", tool_calls=[call("search_document_knowledge", {"query": "政策"})])
            return AIMessage(content="当前检索未发现相关证据。")

    model = Model()
    deps = replace(dependencies(service), model_provider=lambda: model)
    graph = build_base_graph().compile(checkpointer=MemorySaver())
    agent = AgentService(deps, graph)
    result = await agent.invoke([HumanMessage(content="找政策")], thread_id="test:scope",
        retrieval_scope=DocumentScope(source_file="a.pdf", page_start=3))
    assert "【调用方指定的本轮知识范围】" in model.prompts[0]
    calls = [m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    assert len(calls) == 2 and all(m.tool_calls[0]["args"]["source_file"] == "a.pdf" for m in calls)
    assert len(service.searches) == 1 and service.searches[0][1]["scope"].source_file == "a.pdf"
    payloads = [json.loads(m.content) for m in result["messages"] if isinstance(m, ToolMessage)]
    assert payloads[-1]["error"]["code"] == "DUPLICATE_TOOL_QUERY"
    second = await agent.invoke([HumanMessage(content="聊个新主题")], thread_id="test:scope")
    assert second["retrieval_scope"] is None
    assert "【调用方指定的本轮知识范围】" not in model.prompts[-1]


@pytest.mark.asyncio
async def test_disabled_knowledge_tools_do_not_read_anchors_during_scope_check():
    service = FakeRag()

    async def forbidden_reader(ids):
        pytest.fail("禁用工具不能通过范围检查触发原文读取")

    deps = replace(dependencies(service, chunk_reader=forbidden_reader), config=AgentContext(enable_tools=False))
    state = State(messages=[HumanMessage(content="问题"), AIMessage(content="", tool_calls=[
        call("read_internal_evidence", {"anchor_chunk_id": "anchor"}),
    ])], retrieval_scope=asdict(DocumentScope(source_file="a.pdf")))
    result = await execute_dynamic_tools(state, {}, deps)
    payload = json.loads(next(m.content for m in result["messages"] if isinstance(m, ToolMessage)))
    assert payload["error"]["code"] == "TOOL_DISABLED"


def test_table_continuation_uses_only_evidence_tool():
    evidence = TableEvidence(
        evidence_id="table_evidence_part", anchor_chunk_id="anchor", document_id="doc",
        table_block_id="table", source_file="a.pdf", source_pages=(3,), content="表格内容",
        row_start=0, row_end=3, total_rows=10, truncated=True, next_row_start=3,
    )
    content = table_evidence_item(evidence)["content"]
    assert "read_internal_evidence" in content and "query_internal_knowledge" not in content
    assert "block_id='table'" in content and "row_start=3" in content


def test_removed_search_factory_is_not_exported():
    import agent_tools
    import agent_tools.rag as rag
    from agent_tools.presentation import TOOL_PROGRESS_LABELS

    assert not hasattr(agent_tools, "create_rag_tool")
    assert not hasattr(rag, "create_rag_tool")
    assert rag.__all__ == ["create_search_tools"]
    assert "query_internal_knowledge" not in TOOL_PROGRESS_LABELS


def test_prompt_comparison_script_composes_current_search_and_read_capabilities():
    from tests.manual.compare_research_prompts import ALLOWED_TOOLS, make_dependencies

    service = SimpleNamespace(get_chunks_by_ids=None, read_table_evidence=None, read_figure_evidence=None)
    deps = make_dependencies(AgentContext(), service)
    assert deps.knowledge_tool_names() == ALLOWED_TOOLS
    assert deps.tool_names_for(ToolCapability.EVIDENCE_READING) == frozenset({"read_internal_evidence"})
    assert "query_internal_knowledge" not in {tool.name for tool in deps.tools}
