"""模型视图隐藏诊断，但保留工具续读、证据边界和内部校验数据。"""

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from knowledge.contracts import PageEvidence
from react_agent.agent.context_management import (
    ContextBudget, EvidenceSnapshot, TurnMemory, build_finalization_context, build_model_context,
)
from react_agent.agent.context_management.images import with_image_reference_index
from react_agent.agent.context_management.evidence import render_evidence_index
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
        "meta": {"result_kind": "evidence_catalog", "anchor_chunk_id": "anchor-1",
                 "timings": {"read": 2}},
    }
    original = deepcopy(payload)
    state = state_with_payload(payload)
    context = build_model_context(state, config(), system_prompt="系统", directive=None)
    visible = json.loads(context.messages[-1].content)
    target = visible["data"]["items"][0]
    assert visible["meta"]["anchor_chunk_id"] == "anchor-1"
    assert target["content"] == "[来源：report.pdf 第33页]"
    assert "source_pages" not in target and target["header_preview"] == "年份 | 数量"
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
    result = await tool.ainvoke({"anchor_chunk_id": visible["meta"]["anchor_chunk_id"], "action": "table",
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
    assert "report.pdf 第23、24页" in rendered and '"excerpt_truncated":true' in rendered
    assert '"source_pages"' not in rendered and '"source"' not in rendered
    assert '"uncertain":true' in rendered
    assert state.messages[-1].content == original


def test_finalizer_catalog_keeps_evidence_boundary_without_read_instructions():
    state = state_with_payload({
        "ok": True, "tool": "read_internal_evidence", "query": "运营平台数",
        "data": {"items": [{"block_id": "internal-block", "title": "运营平台数",
                            "source_file": "ERP.pdf", "source_pages": [33]}],
                 "note": "按准确图题和block_id继续读取。"},
        "meta": {"result_kind": "evidence_catalog", "anchor_chunk_id": "internal-anchor"},
    })
    context = build_finalization_context(state, config(), system_prompt="系统", directive=None)
    rendered = context.messages[-1].content
    assert "internal-block" not in rendered and "继续读取" not in rendered
    assert "internal-anchor" not in rendered
    assert "不是图表内容证据" in rendered and "ERP.pdf" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("position", [
    {"anchor_chunk_id": "unit-original"},
    {"source_file": "report.pdf", "page_start": 33, "strict_pages": True},
])
async def test_catalog_model_view_can_continue_with_returned_anchor(position):
    reads = []

    async def catalog(anchor):
        reads.append(anchor)
        return (PageEvidence("table-1", "table", "report.pdf", (33,), "运营平台数"),)

    async def table(anchor, **kwargs):
        assert anchor == reads[0]
        assert kwargs["table_block_id"] == "table-1"
        return ()

    tool = create_evidence_tool(
        retrieval_service=SimpleNamespace(list_page_evidence=catalog, read_table_evidence=table),
        vision_reader=FigureQuestionReader(FigureReaderConfig()),
    )
    payload = await tool.ainvoke({**position, "action": "list"})
    assert payload["ok"]
    original = deepcopy(payload)
    context = build_model_context(state_with_payload(payload), config(),
                                  system_prompt="系统", directive=None)
    visible = json.loads(context.messages[-1].content)
    result = await tool.ainvoke({
        "anchor_chunk_id": visible["meta"]["anchor_chunk_id"],
        "action": "table", "block_id": visible["data"]["items"][0]["block_id"],
    })
    assert result["ok"]
    assert payload == original
    final = build_finalization_context(state_with_payload(payload), config(),
                                       system_prompt="系统", directive=None)
    assert reads[0] not in str(final.messages[-1].content)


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
        catalog = json.loads(next(line for line in content.splitlines() if line.startswith("[{")))
        assert catalog[0]["content"] == "[来源：ERP.pdf 第33页]"
        assert "source_file" not in catalog[0] and "source_pages" not in catalog[0]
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
    assert "source_file" not in rendered and "source_page" not in rendered
    assert state.conversation_evidence[0]["chunk_id"] == "history-internal"


@pytest.mark.parametrize("prefixed", [False, True])
def test_model_input_has_one_inline_source_and_keeps_raw_retrieval_intact(prefixed):
    prefix = "[来源：多页报告.pdf 第1、3页]"
    body = "原始值：12.345亿元；表头与单位待核验。"
    item = {"chunk_id": "anchor", "source": "多页报告.pdf", "page": 1,
            "source_pages": [3, 1, 3], "doc_type": "table", "uncertain": True,
            "content": prefix + "\n" + body if prefixed else body}
    state = state_with_payload({
        "ok": True, "tool": "query_internal_knowledge", "query": "数值",
        "data": {"results": [item], "has_relevant_content": True},
        "meta": {"result_kind": "knowledge_retrieval"},
    })
    original = state.messages[-1].content
    context = build_model_context(state, config(), system_prompt="系统", directive=None)
    result = json.loads(context.messages[-1].content)["data"]["results"][0]
    assert result["content"] == prefix + "\n" + body
    assert result["content"].count("[来源：") == 1 and result["uncertain"] is True
    assert result["chunk_id"] == "anchor"
    assert not {"source", "source_file", "page", "source_page", "source_pages"} & result.keys()
    assert state.messages[-1].content == original


def test_index_omits_a_prefix_that_consumed_the_entire_excerpt():
    source = "长报告名称" * 80 + ".pdf"
    record = {"source": source, "page": 23, "chunk_id": "anchor",
              "excerpt": f"[来源：{source} 第23页]\n实际内容"}
    rendered = render_evidence_index([record], max_excerpt_chars=120)
    assert source not in rendered and "[来源：" not in rendered
    assert "另有 1 条候选片段未纳入索引" in rendered
    assert record["source"] == source


@pytest.mark.parametrize("limit", [256, 512, 1024, 2048])
def test_budget_never_sends_a_truncated_source_as_evidence(limit):
    source = "长报告名称" * 20 + ".pdf"
    prefix = f"[来源：{source} 第23页]"
    payload = {
        "ok": True, "tool": "query_internal_knowledge", "query": "指标",
        "data": {"results": [{"chunk_id": "anchor", "source": source, "page": 23,
                              "content": prefix + "\n" + "实际证据内容" * 500}],
                 "has_relevant_content": True},
        "meta": {"result_kind": "knowledge_retrieval"},
    }
    visible = json.loads(project_tool_content(json.dumps(payload, ensure_ascii=False), limit))
    for item in visible["data"]["results"]:
        assert item["content"].startswith(prefix + "\n")
        assert item["content"].split("\n", 1)[1].strip()
        assert "source" not in item and "page" not in item
    if not visible["data"]["results"]:
        assert visible["meta"]["retrieval_hit"] is True
        assert visible["meta"]["omitted_results"] == 1


@pytest.mark.parametrize("content", [
    "[来源：report.pdf 第23页]", "[来源：report.pdf 第", "[来源：report.pdf 第23页]\n…",
])
def test_source_without_body_is_omitted_from_agent_and_finalizer(content):
    state = state_with_payload({
        "ok": True, "tool": "query_internal_knowledge", "query": "指标",
        "data": {"results": [{"chunk_id": "anchor", "source": "report.pdf", "page": 23,
                              "content": content}], "has_relevant_content": True},
        "meta": {"result_kind": "knowledge_retrieval"},
    })
    original = state.messages[-1].content
    context = build_model_context(state, config(), system_prompt="系统", directive=None)
    result = json.loads(context.messages[-1].content)
    assert result["data"]["results"] == [] and result["meta"]["omitted_results"] == 1
    final = build_finalization_context(state, config(), system_prompt="系统", directive=None)
    assert "report.pdf" not in final.messages[-1].content
    assert "不得据此断言其内容" in final.messages[-1].content
    assert state.messages[-1].content == original
