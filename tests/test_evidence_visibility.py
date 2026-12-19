"""模型视图隐藏诊断，但保留工具续读、证据边界和内部校验数据。"""

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from react_agent.agent.context_management import (
    ContextBudget, EvidenceSnapshot, TurnMemory, build_finalization_context, build_model_context,
)
from react_agent.agent.context_management.images import with_image_reference_index
from react_agent.agent.context_management.projection import project_tool_content
from react_agent.agent.contracts.state import State


def config():
    return SimpleNamespace(enable_history_truncation=False, max_history_tokens=64000)


def state_with_payload(payload):
    return State(messages=[
        HumanMessage(content="核对原表数值"),
        AIMessage(content="", tool_calls=[{
            "id": "call-1", "name": "query_internal_knowledge", "args": {"query": "数值"},
        }]),
        ToolMessage(name="query_internal_knowledge", tool_call_id="call-1",
                    content=json.dumps(payload, ensure_ascii=False)),
    ])


@pytest.mark.asyncio
async def test_active_model_can_read_catalog_target_without_seeing_fingerprints():
    payload = {
        "ok": True, "tool": "read_internal_evidence", "query": "核对数值",
        "data": {"items": [{
            "block_id": "table-1", "kind": "table", "title": "运营平台数",
            "source_file": "report.pdf", "source_pages": [33], "row_count": 8,
            "header_preview": "年份 | 数量", "quality_state": "uncertain",
            "sha256": "a" * 64,
        }]},
        "meta": {"result_kind": "evidence_catalog", "timings": {"read": 2}},
    }
    original = deepcopy(payload)
    state = state_with_payload(payload)
    context = build_model_context(state, config(), system_prompt="系统", directive=None)
    visible = json.loads(context.messages[-1].content)
    target = visible["data"]["items"][0]
    assert target["source_pages"] == [33] and target["header_preview"] == "年份 | 数量"
    assert target["quality_state"] == "uncertain"
    assert "sha256" not in context.messages[-1].content
    assert "timings" not in visible["meta"]
    reads = []

    async def read(anchor, **kwargs):
        reads.append((anchor, kwargs))
        return ()

    tool = create_evidence_tool(
        retrieval_service=SimpleNamespace(read_table_evidence=read),
        vision_reader=FigureQuestionReader(FigureReaderConfig()),
    )
    result = await tool.ainvoke({"anchor_chunk_id": "anchor-1", "action": "table",
                                "block_id": target["block_id"], "row_query": "2025"})
    assert result["ok"] and reads[0][1]["table_block_id"] == "table-1"
    assert reads[0][1]["page_scope"] is True
    assert payload == original
    assert json.loads(state.messages[-1].content)["data"]["items"][0]["sha256"] == "a" * 64


def test_finalizer_hides_locators_but_preserves_source_body_and_evidence_limits():
    item = {
        "chunk_id": "table_evidence_internal", "anchor_chunk_id": "anchor-internal",
        "table_block_id": "table-internal", "input_sha256": "b" * 64,
        "source": "report.pdf", "source_pages": [23, 24], "page": 23,
        "uncertain": True, "issues": ["table_headers_unknown"], "row_start": 2,
        "row_end": 3, "total_rows": 12, "content_truncated": True,
        "content": (
            "[来源：report.pdf 第23、24页；关联命中 anchor-internal]\n"
            "再次读取使用原始anchor_chunk_id='anchor-internal'；当前chunk_id是临时证据ID，不能用于查库。\n"
            "仅含行区间[2, 3)，共12行；不是全表，不得据此做全表计数或排名。\n"
            "继续读取可调用query_internal_knowledge，table_chunk_id='anchor-internal'。\n"
            "原文内容：数量约4个；业务字段sha256也可能出现在文档正文。"
        ),
    }
    state = state_with_payload({
        "ok": True, "tool": "query_internal_knowledge", "query": "核对数值",
        "data": {"results": [item], "has_relevant_content": True},
        "meta": {"result_kind": "knowledge_retrieval", "cache_hit": True},
    })
    original = state.messages[-1].content
    context = build_finalization_context(state, config(), system_prompt="系统", directive=None)
    rendered = str(context.messages[-1].content)
    for value in ("anchor-internal", "table-internal", "table_evidence_internal", "b" * 64):
        assert value not in rendered
    assert "数量约4个" in rendered and "业务字段sha256" in rendered
    assert "不是全表" in rendered and "table_headers_unknown" in rendered
    assert '"source_pages":[23,24]' in rendered and '"excerpt_truncated":true' in rendered
    assert '"uncertain":true' in rendered
    assert state.messages[-1].content == original


def test_finalizer_catalog_keeps_evidence_boundary_without_read_instructions():
    state = state_with_payload({
        "ok": True, "tool": "read_internal_evidence", "query": "运营平台数",
        "data": {"items": [{"block_id": "internal-block", "title": "运营平台数",
                            "source_file": "ERP.pdf", "source_pages": [33]}],
                 "note": "按准确图题和block_id继续读取。"},
        "meta": {"result_kind": "evidence_catalog"},
    })
    context = build_finalization_context(state, config(), system_prompt="系统", directive=None)
    rendered = context.messages[-1].content
    assert "internal-block" not in rendered and "继续读取" not in rendered
    assert "不是图表内容证据" in rendered and "ERP.pdf" in rendered


@pytest.mark.parametrize("question,enabled,has_catalog", [
    ("重新查看上一张图", True, True),
    ("汽车行业2026年十大趋势是什么？", True, False),
    ("重新查看上一张图", False, False),
])
def test_history_image_catalog_is_task_scoped_and_does_not_expose_integrity_fields(
    question, enabled, has_catalog,
):
    ref = {"anchor_chunk_id": "anchor", "figure_block_id": "figure",
           "asset_id": "internal-asset", "sha256": "c" * 64,
           "source_file": "ERP.pdf", "source_pages": [33], "query": "核对数量"}
    state = State(messages=[HumanMessage(content=question)], image_references=[ref])
    projected = with_image_reference_index(state, tools_enabled=enabled)
    content = projected.messages[-1].content
    assert ("历史图片引用目录" in content) is has_catalog
    assert "internal-asset" not in content and "c" * 64 not in content
    if has_catalog:
        assert "anchor_chunk_id" in content and "figure_block_id" in content
        assert "ERP.pdf" in content
    assert state.messages[-1].content == question and state.image_references == [ref]


def test_non_evidence_business_fields_and_user_text_are_not_recursively_filtered():
    payload = {"ok": True, "tool": "sql", "data": {"rows": [{
        "sha256": "业务值", "chunk_id": "业务编号", "source_page": 23,
    }]}, "meta": {"row_count": 1, "timings": {"sql": 1}}}
    visible = json.loads(project_tool_content(json.dumps(payload), 10000))
    assert visible["data"] == payload["data"] and visible["meta"]["row_count"] == 1
    assert "timings" not in visible["meta"]
    state = state_with_payload(payload)
    state = replace(state, messages=[HumanMessage(content="解释sha256、chunk_id字段"),
                                     *state.messages[1:]])
    context = build_model_context(state, config(), system_prompt="系统", directive=None)
    assert context.messages[1].content == "解释sha256、chunk_id字段"


@pytest.mark.parametrize("with_memory", [False, True])
def test_finalizer_does_not_reintroduce_history_ids_during_budget_projection(with_memory):
    memory = TurnMemory(
        turn_id="history-human", user_messages=("旧问题",), final_answer="旧回答",
        evidence=(EvidenceSnapshot(kind="rag", query="旧查询", exact_excerpt="原文证据",
                                   source_file="old.pdf", source_page=8,
                                   chunk_id="history-internal", rank=1,
                                   tool_message_id="history-tool"),),
        source_message_ids=("history-human", "history-answer"),
    )
    state = State(
        messages=[HumanMessage(id="history-human", content="旧问题"),
                  AIMessage(id="history-answer", content="旧回答"),
                  HumanMessage(content="回顾之前的证据")],
        conversation_turn_memories=[memory.to_state()] if with_memory else [],
        conversation_evidence=[{"source": "old.pdf", "page": 8,
                                "chunk_id": "history-internal", "queries": ["旧查询"]}],
    )
    context = build_finalization_context(
        state, config(), system_prompt="系统", directive=None,
        budget=ContextBudget(max_input_tokens=4000, reserved_completion_tokens=100,
                             safety_margin_tokens=0),
    )
    rendered = str(context.messages)
    assert "old.pdf" in rendered
    assert "history-internal" not in rendered and "tool_message_id" not in rendered
    assert state.conversation_evidence[0]["chunk_id"] == "history-internal"
