"""主模型读图：真实工具引用、瞬态多模态输入和跨轮回取。"""
from dataclasses import replace
import base64
import hashlib
import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
import pytest

from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from knowledge.contracts import FigureEvidence
from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import AgentDependencies, ToolCapability
from react_agent.agent.contracts.state import State
from react_agent.agent.context_management.images import merge_image_references
from react_agent.agent.image_input import load_image_messages
from react_agent.agent.model_execution import invoke_chat_model
from react_agent.agent.workflow.graph import build_base_graph


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jA1sAAAAASUVORK5CYII=')


def evidence(block='figure'):
    return FigureEvidence('anchor', 'document', block, 'report.pdf', (3,), 'asset',
                          hashlib.sha256(PNG).hexdigest(), 'image/png',
                          base64.b64encode(PNG).decode(), '图题：运营平台数量，单位：个', 'uncertain')


def reference(block='figure'):
    e = evidence(block)
    return {'anchor_chunk_id': e.anchor_chunk_id, 'figure_block_id': block,
            'asset_id': e.asset_id, 'sha256': e.sha256, 'source_file': e.source_file,
            'source_pages': [3], 'query': '核对年份与数量'}


def has_image(messages):
    return any(isinstance(m.content, list) and any(
        b.get('type') == 'image_url' for b in m.content if isinstance(b, dict))
        for m in messages if hasattr(m, 'content'))


@pytest.mark.asyncio
async def test_reference_tool_does_not_call_independent_vision_or_persist_bytes():
    async def read(anchor, block):
        return evidence(block)
    reader = FigureQuestionReader(FigureReaderConfig(enabled=True))
    async def forbidden(*args):
        pytest.fail('direct mode must not call a second model')
    reader.read = forbidden
    tool = create_evidence_tool(retrieval_service=SimpleNamespace(read_figure_evidence=read),
                                vision_reader=reader, direct_images=True)
    result = await tool.ainvoke({'anchor_chunk_id': 'anchor', 'block_id': 'figure',
                                'action': 'figure', 'query': '核对年份与数量'})
    assert result['ok'] and result['data']['image_reference'] == reference()
    assert base64.b64encode(PNG).decode() not in json.dumps(result)
    assert result['meta']['result_kind'] == 'figure_reference'


@pytest.mark.asyncio
async def test_graph_keeps_only_references_and_history_requires_explicit_selection():
    reads = []
    async def read(anchor, block):
        reads.append((anchor, block))
        return evidence(block)
    tool = create_evidence_tool(retrieval_service=SimpleNamespace(read_figure_evidence=read),
        vision_reader=FigureQuestionReader(FigureReaderConfig(enabled=True)), direct_images=True)
    class Model:
        calls = 0
        def bind_tools(self, tools):
            return self
        async def ainvoke(self, messages, **kwargs):
            self.calls += 1
            assert 'sha256' not in str(messages) and 'asset_id' not in str(messages)
            if self.calls in (1, 4):
                assert not has_image(messages)
                if self.calls == 4:
                    assert 'figure_block_id' in str(messages)
                return AIMessage(content='', tool_calls=[{'id': f'call{self.calls}',
                    'name': tool.name, 'args': {'anchor_chunk_id': 'anchor', 'block_id': 'figure',
                    'action': 'figure', 'query': '核对年份与数量'}}])
            if self.calls == 3:
                assert not has_image(messages)
                return AIMessage(content='上一张图来自report.pdf第3页；本次未重新看图。')
            assert has_image(messages)
            return AIMessage(content='已看见原图。[report.pdf 第3页]')
    model = Model()
    deps = AgentDependencies(config=AgentContext(enable_web_search=False),
        model_provider=lambda: model, tools=(tool,), load_figure_evidence=read,
        tool_capabilities={tool.name: frozenset({ToolCapability.EVIDENCE_READING})})
    graph = build_base_graph().compile(checkpointer=MemorySaver())
    config = {'configurable': {'thread_id': 'offline:main-images'}}
    for question in ['核对原图', '上一张图的来源？', '重新查看上一张图']:
        result = await graph.ainvoke({'messages': [HumanMessage(content=question)]},
                                    context=deps, config=config)
        persisted = json.dumps(result, default=str, ensure_ascii=False)
        assert 'data:image/' not in persisted and base64.b64encode(PNG).decode() not in persisted
        assert result['image_references'] == [reference()]
    assert model.calls == 5 and len(reads) == 4


@pytest.mark.parametrize('kind', ['agent', 'finalizer'])
@pytest.mark.asyncio
async def test_both_model_paths_see_images_without_image_token_estimation(kind):
    class Model:
        async def ainvoke(self, messages, **kwargs):
            assert has_image(messages)
            assert '单位：个' in str(messages)
            assert 'sha256' not in str(messages) and 'asset_id' not in str(messages)
            return AIMessage(content='原图已核对', usage_metadata={
                'input_tokens': 12000, 'output_tokens': 10, 'total_tokens': 12010})
    async def read(anchor, block):
        return evidence(block)
    state = State(messages=[HumanMessage(content='核对原图')],
                  turn_image_references=[reference()], image_references=[reference()])
    deps = AgentDependencies(config=AgentContext(enable_tools=False),
        model_provider=Model, tools=(), load_figure_evidence=read, model_ref='test:images')
    _, update = await invoke_chat_model(state, deps, None, allow_tools=False,
                                        directive=None, context_kind=kind)
    d = update['last_context_diagnostics']
    assert d['image_count'] == 1 and d['image_bytes'] == len(PNG)
    assert d['image_tokens_estimated'] is False and d['estimate_error_ratio'] is None
    assert state.messages[0].content == '核对原图'


@pytest.mark.asyncio
async def test_changed_source_is_not_sent_and_failures_do_not_leak_provider_payload():
    async def read(anchor, block):
        return replace(evidence(), sha256='f' * 64)
    messages, metrics = await load_image_messages([reference()], read)
    assert not has_image(messages) and metrics['image_load_failures'] == 1
    assert '本次未见原图' in messages[0].content
    assert 'sha256' not in str(messages) and 'asset_id' not in str(messages)


@pytest.mark.asyncio
async def test_no_fixed_image_count_limit_and_same_reference_is_deduplicated():
    async def read(anchor, block):
        return evidence(block)
    refs = [reference(f'figure-{i}') for i in range(5)]
    messages, metrics = await load_image_messages(refs + refs, read)
    assert len(messages) == metrics['image_count'] == 5


def test_unregistered_tools_and_failed_or_malformed_payloads_cannot_select_images():
    def message(ok=True, meta=None):
        return ToolMessage(name='other', tool_call_id='call', content=json.dumps({
            'ok': ok, 'meta': meta, 'data': {'image_reference': reference()}}))
    assert merge_image_references([], [message(meta={'result_kind': 'figure_reference'})],
                                  frozenset({'read_internal_evidence'})) == []
    assert merge_image_references([], [message(), message(False)], frozenset({'other'})) == []


@pytest.mark.parametrize('enabled,mode,attached', [
    (True, 'main_model', True), (True, 'reader', False), (False, 'main_model', False),
])
def test_runtime_injects_main_model_image_port_only_for_enabled_direct_mode(monkeypatch, enabled, mode, attached):
    from react_agent.runtime import container
    monkeypatch.delenv('FIGURE_READER_ENABLED', raising=False)
    monkeypatch.delenv('FIGURE_READER_MODE', raising=False)
    config = FigureReaderConfig(enabled=enabled, mode=mode)
    monkeypatch.setattr(container.settings.tools, 'figure_reader', config)
    async def read(anchor, block):
        return evidence(block)
    deps = container._compose_agent_dependencies(AgentContext(enable_web_search=False),
                                                SimpleNamespace(read_figure_evidence=read))
    if attached:
        assert deps.load_figure_evidence is read
    else:
        assert deps.load_figure_evidence is None


def test_enabled_main_model_requires_figure_method_on_rag_service(monkeypatch):
    from react_agent.runtime import container

    monkeypatch.delenv("FIGURE_READER_ENABLED", raising=False)
    monkeypatch.delenv("FIGURE_READER_MODE", raising=False)
    monkeypatch.setattr(
        container.settings.tools,
        "figure_reader",
        FigureReaderConfig(enabled=True, mode="main_model"),
    )
    with pytest.raises(AttributeError, match="read_figure_evidence"):
        container._compose_agent_dependencies(
            AgentContext(enable_web_search=False), SimpleNamespace(),
        )
