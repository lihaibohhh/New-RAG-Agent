"""证据读取不占用搜索配额，仍保留来源记录和全局执行边界。"""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
import pytest

from agent_tools.contracts.results import tool_success
from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import AgentDependencies, ToolCapability
from react_agent.agent.tool_flow import (
    count_attempted_rag_calls_in_current_turn,
    count_attempted_tool_calls_in_current_turn,
)
from react_agent.agent.tool_flow.execution import _apply_tool_call_budgets
from react_agent.agent.workflow.graph import build_base_graph


@pytest.mark.asyncio
async def test_graph_reads_evidence_after_search_budget_is_exhausted_without_counting_misses():
    reads = []

    def search_reports(query: str) -> dict:
        return tool_success(
            tool_name="search_reports", query=query,
            data={"results": [{"chunk_id": "anchor", "source": "report.pdf",
                                "page": 23, "content": "目标图表位于本页。"}],
                  "has_relevant_content": True},
            meta={"result_kind": "knowledge_retrieval"},
        )

    def read_evidence(anchor_chunk_id: str, action: str, query: str) -> dict:
        reads.append(query)
        if action == "list":
            return tool_success(tool_name="read_evidence", query=query,
                                data={"items": []}, meta={"result_kind": "evidence_catalog"})
        items = [] if len(reads) < 7 else [{
            "chunk_id": "table_evidence_last", "anchor_chunk_id": anchor_chunk_id,
            "source": "report.pdf", "page": 23, "content": "2025年数量为4个。",
        }]
        return tool_success(tool_name="read_evidence", query=query,
                            data={"results": items, "has_relevant_content": bool(items)},
                            meta={"result_kind": "knowledge_retrieval"})

    class Model:
        calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                name, args = "search_reports", {"query": "运营平台数量"}
            elif self.calls <= 8:
                name, args = "read_evidence", {
                    "anchor_chunk_id": "anchor", "action": "list" if self.calls == 2 else "table",
                    "query": f"target-{self.calls}",
                }
            else:
                assert "2025年数量为4个" in str(messages)
                return AIMessage(content="2025年数量为4个。[report.pdf 第23页]")
            return AIMessage(content="", tool_calls=[{
                "id": f"call-{self.calls}", "name": name, "args": args,
            }])

    tools = (StructuredTool.from_function(search_reports, description="搜索报告"),
             StructuredTool.from_function(read_evidence, description="读取已有证据"))
    model = Model()
    deps = AgentDependencies(
        config=AgentContext(rag_call_limit=1, rag_soft_call_limit=1, max_tool_batches=10,
                            max_model_rounds=12, recursion_limit=100),
        model_provider=lambda: model, tools=tools,
        tool_capabilities={"search_reports": frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL}),
                           "read_evidence": frozenset({ToolCapability.EVIDENCE_READING})},
    )
    result = await build_base_graph().compile().ainvoke(
        {"messages": [HumanMessage(content="核对图表")]}, context=deps,
        config={"recursion_limit": 100},
    )
    assert len(reads) == 7 and result["consecutive_failures"] == 0
    assert count_attempted_rag_calls_in_current_turn(
        result["messages"], retrieval_tool_names=deps.tool_names_for(ToolCapability.KNOWLEDGE_RETRIEVAL),
    ) == 1
    assert count_attempted_tool_calls_in_current_turn(result["messages"]) == 8
    assert result["turn_evidence"][-1]["source"] == "report.pdf"
    assert result["turn_evidence"][-1]["page"] == 23
    assert result["turn_evidence"][-1]["excerpt"] == "2025年数量为4个。"
    payloads = [json.loads(m.content) for m in result["messages"] if isinstance(m, ToolMessage)]
    assert all(payload["ok"] for payload in payloads)


@pytest.mark.parametrize("total,expected", [(0, "DUPLICATE_TOOL_QUERY"),
                                           (13, "TOTAL_TOOL_CALL_BUDGET_EXHAUSTED")])
def test_evidence_reads_keep_duplicate_and_total_budget_guards(total, expected):
    call = {"name": "read_evidence", "id": "a", "args": {
        "anchor_chunk_id": "anchor", "action": "figure", "block_id": "figure", "query": "单位",
    }}
    allowed, blocked = _apply_tool_call_budgets(
        [call, {**call, "id": "b"}], messages=[], attempted_rag=6, attempted_search=0,
        attempted_total=total, config=AgentContext(),
        retrieval_tool_names=frozenset({"search_reports"}), search_tool_names=frozenset(),
    )
    assert len(allowed) == (1 if total == 0 else 0)
    assert blocked[0][1] == expected
