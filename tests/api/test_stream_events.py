"""工具结果状态与用户可见首字时间的离线回归。"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from api.routes.v1 import chat


@pytest.mark.parametrize("output,expected", [
    ({"ok": False}, False),
    ('{"ok":false}', False),
    (ToolMessage(content='{"ok":false,"error":{"code":"BAD_INPUT"}}',
                 tool_call_id="failed"), False),
    (ToolMessage(content="工具执行异常", tool_call_id="error", status="error"), False),
    (ToolMessage(content='{"ok":true}', tool_call_id="error", status="error"), False),
    (ToolMessage(content='{"ok":true}', tool_call_id="success"), True),
    ({"ok": True}, True),
    ('{"ok":true}', True),
    ("普通工具输出", True),
    ("[]", True),
])
def test_tool_result_status_matches_payload(output, expected):
    frame = chat._map_event(
        {"event": "on_tool_end", "name": "read_internal_evidence",
         "data": {"output": output}}, {}, None, 0,
    )
    assert frame.startswith("event: tool_result\n")
    assert json.loads(frame.split("data: ", 1)[1])["ok"] is expected


@pytest.mark.parametrize("initial,expected", [(None, 5000), (123, 123), (0, 0)])
def test_answer_commit_only_sets_missing_ttft(monkeypatch, initial, expected):
    monkeypatch.setattr(chat.time, "perf_counter", lambda: 15.0)
    state = {"ttft_ms": initial}
    frame = chat._map_event(
        {"event": "on_chain_end", "parent_ids": [], "data": {"output": {
            "messages": [HumanMessage(content="问题"), AIMessage(content="最终回答")],
        }}}, state, None, 10.0,
    )
    assert frame.startswith("event: answer_commit\n")
    assert state["ttft_ms"] == expected


def test_stream_ttft_survives_final_answer_commit(monkeypatch):
    clock = iter([10.125, 15.0])
    monkeypatch.setattr(chat.time, "perf_counter", lambda: next(clock))
    state = {"ttft_ms": None}
    token = chat._map_event(
        {"event": "on_chat_model_stream", "data": {"chunk": AIMessage(content="首字")}},
        state, None, 10.0,
    )
    assert token.startswith("event: token\n")
    assert state["ttft_ms"] == 125
    commit = chat._map_event(
        {"event": "on_chain_end", "parent_ids": [], "data": {"output": {
            "messages": [HumanMessage(content="问题"), AIMessage(content="完整回答")],
        }}}, state, None, 10.0,
    )
    assert commit.startswith("event: answer_commit\n")
    assert state["ttft_ms"] == 125
