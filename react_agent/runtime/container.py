"""Application composition root for process-level services and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import (
    AgentDependencies,
    FigureEvidenceLoader,
    ToolCapability,
)
from react_agent.agent.workflow.graph import compile_agent_graph
from react_agent.agent.service import AgentService
from react_agent.conversations.configuration import normalize_checkpoint_backend
from react_agent.conversations.contracts import ConversationPersistenceConfig
from react_agent.conversations.infrastructure.checkpointer_factory import (
    CheckpointerFactory,
)
from react_agent.conversations.service import ConversationService
from react_agent.configuration.settings import settings
from knowledge.client import create_configured_rag_service
from knowledge.services import RagService
from agent_tools.documents.docx import create_docx_tool
from agent_tools.documents.excel import create_excel_tool
from agent_tools.documents.markdown import create_markdown_tool
from agent_tools.rag import create_search_tools
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from agent_tools.search import create_search_tool
from react_agent.models import load_chat_model
from react_agent.metering import estimate_configured_model_cost
from react_agent.skills import build_builtin_skill_registry


@dataclass(frozen=True)
class ApplicationServices:
    """Fully composed application services sharing one Checkpointer instance."""

    agent: AgentService
    conversations: ConversationService
    conversation_persistence: ConversationPersistenceConfig
    effective_checkpoint_backend: str
    _checkpointer_factory: CheckpointerFactory = field(repr=False, compare=False)
    _rag_service: RagService = field(repr=False, compare=False)


@dataclass(frozen=True)
class ApplicationStatus:
    """Read-only process status exposed to health-check adapters."""

    agent_initialized: bool
    requested_checkpoint_backend: str
    checkpoint_backend: str

    @property
    def ready(self) -> bool:
        """Only report ready when the selected persistence backend is active."""
        return self.agent_initialized and (
            self.requested_checkpoint_backend == self.checkpoint_backend
        )


async def create_application_services(
    *,
    agent_context: AgentContext,
    conversation_config: ConversationPersistenceConfig,
) -> ApplicationServices:
    """Create, configure and connect the complete application object graph."""
    checkpointer_factory = CheckpointerFactory()
    checkpointer = await checkpointer_factory.create(conversation_config)
    rag_service = create_configured_rag_service()
    dependencies = _compose_agent_dependencies(agent_context, rag_service)
    graph = compile_agent_graph(checkpointer)
    return ApplicationServices(
        agent=AgentService(dependencies, graph),
        conversations=ConversationService(checkpointer),
        conversation_persistence=conversation_config,
        effective_checkpoint_backend=checkpointer_factory.effective_backend(
            checkpointer
        ),
        _checkpointer_factory=checkpointer_factory,
        _rag_service=rag_service,
    )


def _compose_agent_dependencies(
    agent_context: AgentContext,
    rag_service: RagService,
) -> AgentDependencies:
    """Select the model adapter and the exact tool set injected into Agent."""
    _validate_model_context_budget(agent_context)
    global_tool, scoped_tool = create_search_tools(
        retrieval_service=rag_service,
        max_retries=settings.tools.rag.max_retries,
        timeout=settings.tools.rag.client_timeout,
    )
    image_config = settings.tools.figure_reader
    load_figure_evidence: FigureEvidenceLoader | None = None
    if image_config.enabled and image_config.mode == "main_model":
        load_figure_evidence = rag_service.read_figure_evidence
    evidence_tool = create_evidence_tool(
        retrieval_service=rag_service,
        vision_reader=FigureQuestionReader(image_config),
        direct_images=image_config.mode == "main_model",
    )
    output_dir = settings.storage.OUTPUT_DIR
    excel_tool = create_excel_tool(
        output_dir=output_dir,
        default_mode=settings.tools.excel.mode,
        keep_backup=settings.tools.excel.keep_backup,
    )
    docx_tool = create_docx_tool(output_dir=output_dir)
    markdown_tool = create_markdown_tool(output_dir=output_dir)
    tools: tuple[Any, ...] = (
        excel_tool,
        global_tool,
        scoped_tool,
        evidence_tool,
        docx_tool,
        markdown_tool,
    )
    capabilities = {
        global_tool.name: frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL}),
        scoped_tool.name: frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL}),
        evidence_tool.name: frozenset({ToolCapability.EVIDENCE_READING}),
    }
    if agent_context.enable_web_search:
        search_tool = create_search_tool(
            client_provider=_create_tavily_client,
            max_results=settings.tools.search.max_search_results,
            api_key_configured=bool(settings.secrets.TAVILY_API_KEY.strip()),
            max_retries=settings.tools.search.max_retries,
            timeout=settings.tools.search.timeout,
        )
        tools = (search_tool, *tools)
        capabilities[search_tool.name] = frozenset({ToolCapability.WEB_SEARCH})
    return AgentDependencies(
        config=agent_context,
        model_provider=partial(load_chat_model, settings.llm.model),
        tools=tools,
        tool_capabilities=capabilities,
        skill_registry=build_builtin_skill_registry(),
        model_ref=settings.llm.model,
        cost_estimator=estimate_configured_model_cost,
        model_context_window_tokens=settings.llm.llm_context_window_tokens,
        reserved_completion_tokens=settings.llm.llm_max_tokens,
        chunk_reader=getattr(rag_service, "get_chunks_by_ids", None),
        table_reader=getattr(rag_service, "read_table_evidence", None),
        load_figure_evidence=load_figure_evidence,
    )


def _validate_model_context_budget(agent_context: AgentContext) -> None:
    """Reject model-window settings that leave no room for any input."""
    context_window = settings.llm.llm_context_window_tokens
    if context_window is None:
        return
    reserved = (
        settings.llm.llm_max_tokens
        + agent_context.context_safety_margin_tokens
    )
    if context_window <= reserved:
        raise ValueError(
            "LLM_CONTEXT_WINDOW_TOKENS 必须大于输出预留与安全余量之和："
            f"context_window={context_window}, reserved={reserved}"
        )


def _create_tavily_client(max_results: int) -> Any:
    """Lazily instantiate the concrete search adapter selected by Runtime."""
    from langchain_tavily import TavilySearch

    return TavilySearch(max_results=max_results)


def get_application_status(services: ApplicationServices) -> ApplicationStatus:
    """Project the object graph to the minimal health-check contract."""
    return ApplicationStatus(
        agent_initialized=services.agent.initialized,
        requested_checkpoint_backend=normalize_checkpoint_backend(
            services.conversation_persistence.checkpoint_backend
        ),
        checkpoint_backend=services.effective_checkpoint_backend,
    )


async def close_application_services(services: ApplicationServices) -> None:
    """Release only the resources owned by this application object graph."""
    try:
        await services._rag_service.close()
    finally:
        await services._checkpointer_factory.close()


async def warmup_application_services(
    services: ApplicationServices,
    *,
    wait_seconds: int | float = 120,
) -> dict[str, Any]:
    """Trigger the RAG operational use case without exposing its runtime container."""
    return await services._rag_service.ensure_ready(wait_seconds)
