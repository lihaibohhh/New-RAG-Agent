"""显式付费的真实知识库提示词对照；结果写临时目录，会话仅存内存。"""

from __future__ import annotations

import argparse
import ast
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
import logging
from pathlib import Path
import time
from urllib.parse import urlparse
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from agent_tools.documents.docx import create_docx_tool
from agent_tools.documents.excel import create_excel_tool
from agent_tools.documents.markdown import create_markdown_tool
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from agent_tools.rag import create_search_tools
from knowledge.client import create_configured_rag_service
from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import AgentDependencies, ToolCapability
from react_agent.agent.prompts import SYSTEM_PROMPT
from react_agent.agent.service import AgentService
from react_agent.agent.workflow.graph import compile_agent_graph
from react_agent.configuration.settings import settings
from react_agent.metering import estimate_configured_model_cost
from react_agent.models import load_chat_model
from react_agent.skills import SkillRegistry, parse_skill_markdown


QUESTIONS = (
    '根据《2026医疗智能体应用发展白皮书：从政策范式到临床价值的跃迁》，分别概括两个应用场景和两个落地障碍，逐项注明来源页码。',
    '请查看ERP报告第33页“多平台全域布局”的原图，核对2023年和2025年跨境卖家平均运营平台数量分别约多少个。',
    '请重新查看上一张图，计算2025年相对2023年增加了几个平台、增幅约多少。区分“增加几倍”和“变为几倍”',
    '根据已核验的2023年约2个、2025年约4个端点，计算这两年间的年化复合增速（CAGR），并说明它是否代表每年实际增长相同。',
    '仅依据上述医疗白皮书，分析医疗智能体行业的两个应用场景和两个落地障碍，逐项注明页码，不需要展开其他维度。',
)
ALLOWED_TOOLS = frozenset({'search_knowledge_base', 'search_document_knowledge', 'read_internal_evidence'})
COUNTERS = ('prompt_tokens', 'completion_tokens', 'total_tokens',
            'llm_call_count', 'estimated_cost_cny')


def read_prompt(path: Path) -> str:
    for node in ast.parse(path.read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'SYSTEM_PROMPT'
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError('baseline_system_prompt_missing')


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def make_dependencies(config, rag):
    """通过公共工厂复用正式工具参数，不访问Runtime私有组合函数。"""
    retrieval = create_search_tools(retrieval_service=rag,
                               max_retries=settings.tools.rag.max_retries,
                               timeout=settings.tools.rag.client_timeout)
    evidence = create_evidence_tool(retrieval_service=rag,
                                   vision_reader=FigureQuestionReader(settings.tools.figure_reader),
                                   direct_images=True)
    output = settings.storage.OUTPUT_DIR
    tools = (create_excel_tool(output_dir=output, default_mode=settings.tools.excel.mode,
                               keep_backup=settings.tools.excel.keep_backup),
             *retrieval, evidence, create_docx_tool(output_dir=output),
             create_markdown_tool(output_dir=output))
    return AgentDependencies(
        config=config, tools=tools, model_provider=lambda: load_chat_model(settings.llm.model),
        tool_capabilities={
            **{tool.name: frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL}) for tool in retrieval},
            evidence.name: frozenset({ToolCapability.EVIDENCE_READING}),
        },
        model_ref=settings.llm.model, cost_estimator=estimate_configured_model_cost,
        model_context_window_tokens=settings.llm.llm_context_window_tokens,
        reserved_completion_tokens=settings.llm.llm_max_tokens,
        chunk_reader=rag.get_chunks_by_ids, table_reader=rag.read_table_evidence,
        load_figure_evidence=rag.read_figure_evidence,
    )


class RecordingModel:
    """只保存响应中的用量/工具计划，绝不记录请求或图片字节。"""

    def __init__(self, inner, records, budget):
        self.inner, self.records, self.budget = inner, records, budget

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def bind_tools(self, tools, **kwargs):
        return RecordingModel(self.inner.bind_tools(tools, **kwargs), self.records, self.budget)

    def bind(self, **kwargs):
        return RecordingModel(self.inner.bind(**kwargs), self.records, self.budget)

    async def ainvoke(self, messages, **kwargs):
        if self.budget['calls'] >= self.budget['limit']:
            raise RuntimeError('comparison_model_call_limit')
        self.budget['calls'] += 1
        response = await self.inner.ainvoke(messages, **kwargs)
        calls = list(getattr(response, 'tool_calls', ()) or ())
        if any(call['name'] not in ALLOWED_TOOLS for call in calls):
            raise RuntimeError('comparison_read_only_tools_required')
        self.records.append({
            'calls': calls,
            'usage': getattr(response, 'usage_metadata', None),
            'response_model': response.response_metadata.get('model_name'),
        })
        return response


async def run(args):
    if not args.allow_paid:
        raise ValueError('pass_--allow-paid_to_call_DeepSeek_and_send_document_evidence')
    if not 2 <= args.repeats <= 5:
        raise ValueError('repeats_must_be_between_2_and_5')
    if not settings.llm.model.startswith(('deepseek/', 'ds/')):
        raise ValueError('comparison_requires_configured_deepseek_model')
    if urlparse(settings.secrets.DEEPSEEK_BASE_URL).hostname != 'api.deepseek.com':
        raise ValueError('comparison_requires_authorized_deepseek_endpoint')
    if not settings.tools.figure_reader.enabled or settings.tools.figure_reader.mode != 'main_model':
        raise ValueError('comparison_requires_direct_main_model_images')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to replace an earlier paid run's evidence.
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write('{}')
    baseline_prompt = read_prompt(args.baseline_dir / 'baseline_prompts.py')
    baseline_skill = (args.baseline_dir / 'baseline_skill.md').read_text(encoding='utf-8-sig')
    candidate_skill = Path('react_agent/skills/builtin/industry_market_research/SKILL.md').read_text(encoding='utf-8')
    variants = {'baseline': (baseline_prompt, baseline_skill),
                'candidate': (SYSTEM_PROMPT, candidate_skill)}
    budget = {'calls': 0, 'limit': args.max_calls}
    report = {
        'model': settings.llm.model,
        'temperature': settings.llm.llm_temperature,
        'provider_retries': settings.llm.llm_retries,
        'questions': QUESTIONS,
        'repeats': args.repeats,
        'max_calls': args.max_calls,
        'isolation': 'MemorySaver; no PostgreSQL writes; real read-only Knowledge HTTP; Redis cache may warm',
        'hashes': {name: {'prompt': digest(prompt), 'skill': digest(skill)}
                   for name, (prompt, skill) in variants.items()},
        'prompt_snapshots': {name: {'prompt': prompt, 'skill': skill}
                             for name, (prompt, skill) in variants.items()},
        'sessions': [],
    }

    def save():
        report['attempted_model_calls'] = budget['calls']
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    rag = create_configured_rag_service()
    try:
        for repetition in range(1, args.repeats + 1):
            # Alternate order to avoid always warming the retrieval cache for one arm.
            order = ('baseline', 'candidate') if repetition % 2 else ('candidate', 'baseline')
            order = tuple(name for name in order if name in args.variants)
            for variant in order:
                prompt, skill = variants[variant]
                config = AgentContext(system_prompt=prompt, enable_web_search=False)
                dependencies = make_dependencies(config, rag)
                records = []
                model = RecordingModel(load_chat_model(settings.llm.model), records, budget)
                dependencies = replace(dependencies, model_provider=lambda: model,
                                       skill_registry=SkillRegistry((parse_skill_markdown(skill),)))
                service = AgentService(dependencies, compile_agent_graph(MemorySaver()))
                session = {'repetition': repetition, 'variant': variant,
                           'config': {key: value for key, value in asdict(config).items()
                                      if key != 'system_prompt'}, 'turns': []}
                report['sessions'].append(session)
                thread = f'prompt-comparison:{uuid4()}'
                previous = dict.fromkeys(COUNTERS, 0)
                for number, question in enumerate(QUESTIONS, 1):
                    start, record_start = time.perf_counter(), len(records)
                    try:
                        result = await asyncio.wait_for(service.invoke(
                            [HumanMessage(content=question)], thread_id=thread), timeout=240)
                        messages = result['messages']
                        last_human = max(index for index, message in enumerate(messages)
                                         if isinstance(message, HumanMessage))
                        new_messages = messages[last_human + 1:]
                        answer = next((message.content for message in reversed(new_messages)
                                       if isinstance(message, AIMessage) and not message.tool_calls), '')
                        tools = [{'name': message.name, 'content': message.content}
                                 for message in new_messages if isinstance(message, ToolMessage)]
                        turn = {'number': number, 'question': question, 'answer': answer,
                                'answer_characters': len(str(answer)),
                                'usage': {key: result.get(key, 0) - previous[key] for key in COUNTERS},
                                'calls': records[record_start:], 'tools': tools,
                                'selected_skill': result.get('selected_skill'),
                                'termination_reason': result.get('termination_reason'),
                                'diagnostics': result.get('last_context_diagnostics'),
                                'image_references': result.get('turn_image_references')}
                        # Fail closed if the graph ever starts persisting image payloads.
                        serialized = json.dumps(messages, default=str)
                        if 'data:image/' in serialized:
                            raise RuntimeError('comparison_image_payload_persisted')
                        previous = {key: result.get(key, 0) for key in COUNTERS}
                    except Exception as exc:
                        turn = {'number': number, 'question': question,
                                'error_type': type(exc).__name__, 'calls': records[record_start:]}
                    turn['seconds'] = round(time.perf_counter() - start, 3)
                    session['turns'].append(turn)
                    save()
                    print(json.dumps({'repetition': repetition, 'variant': variant,
                                      'turn': number, 'seconds': turn['seconds'],
                                      'characters': turn.get('answer_characters'),
                                      'usage': turn.get('usage'),
                                      'error_type': turn.get('error_type')}, ensure_ascii=False), flush=True)
                    if 'error_type' in turn:
                        break
    finally:
        save()
        await rag.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-calls', type=int, default=120)
    parser.add_argument('--variants', nargs='+', choices=('baseline', 'candidate'),
                        default=('baseline', 'candidate'))
    parser.add_argument('--allow-paid', action='store_true')
    arguments = parser.parse_args()
    logging.disable(logging.CRITICAL)
    asyncio.run(run(arguments))
