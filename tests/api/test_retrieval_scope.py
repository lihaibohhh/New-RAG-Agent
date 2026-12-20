"""聊天 API 显式知识范围的校验及双路径透传。"""
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from api.models import ChatRequest
from api.routes.v1 import chat
from knowledge.contracts import DocumentScope


@pytest.mark.parametrize("scope", [{}, {"source_file": "a.pdf", "page_start": 0},
                                     {"source_file": "a.pdf", "page_start": 3, "page_end": 2}])
def test_chat_rejects_invalid_scope(scope):
    with pytest.raises(ValidationError):
        ChatRequest(message="问题", retrieval_scope=scope)


@pytest.mark.asyncio
async def test_invoke_forwards_scope_without_changing_user_isolation(monkeypatch):
    async def noop(*args, **kwargs):
        pass

    for name in ("check_rate_limit", "check_token_budget", "record_token_usage"):
        monkeypatch.setattr(chat, name, noop)
    request = ChatRequest(message="政策", session_id="session", retrieval_scope={
        "source_file": "a.pdf", "page_start": 3, "strict_pages": True,
    })

    class Agent:
        model_ref = "test/fake-model"

        async def invoke(self, messages, thread_id, *, retrieval_scope):
            assert thread_id == "user:fake-key:session"
            assert retrieval_scope == DocumentScope(source_file="a.pdf", page_start=3, strict_pages=True)
            return {"messages": [*messages, AIMessage(content="回答")]}

    response = await chat.chat_invoke(request, None, Agent(), "fake-key")
    assert response.content == "回答"


@pytest.mark.asyncio
async def test_stream_forwards_scope_and_closes_normally():
    scope = DocumentScope(document_id="doc", page_start=3)

    class Request:
        async def is_disconnected(self):
            return False

    class Agent:
        async def stream_events(self, messages, thread_id, *, retrieval_scope):
            assert thread_id == "user:test:session" and retrieval_scope == scope
            yield {"event": "on_chain_end", "name": "LangGraph", "parent_ids": [],
                   "data": {"output": {"messages": [*messages, AIMessage(content="回答")]}}}

    frames = [frame async for frame in chat._stream_v1_generator(
        Request(), Agent(), "政策", "user:test:session", "session", retrieval_scope=scope,
    )]
    assert any("event: answer_commit" in frame for frame in frames)
    assert "event: done" in frames[-1]
