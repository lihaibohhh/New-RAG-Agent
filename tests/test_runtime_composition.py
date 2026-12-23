from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from langchain_core.messages import HumanMessage

from react_agent.agent.config import AgentContext
from react_agent.agent.contracts.dependencies import (
    AgentDependencies,
    ToolCapability,
)
from react_agent.agent.service import AgentService
from react_agent.conversations import load_conversation_persistence_config
from react_agent.conversations.contracts import (
    ConversationPersistenceConfig,
    ConversationPersistenceInitializationError,
)
from react_agent.conversations.infrastructure import (
    checkpointer_factory as checkpointer_factory_module,
)
from react_agent.conversations.infrastructure.checkpointer_factory import (
    CheckpointerFactory,
)
from react_agent.configuration.settings import LLMConfig, Settings
from knowledge.contracts import (
    KnowledgeDocument,
    KnowledgeNotReadyError,
    RetrievedChunk,
    RetrievalResult,
    WarmupStatus,
)
from knowledge.ingestion.service import IngestionPipeline
from knowledge.rag.runtime import RagWarmupManager
from knowledge.runtime import create_knowledge_services
from knowledge.services import IngestionService, RagService
from knowledge.settings import KnowledgeSettings
from react_agent.runtime import container
from react_agent.runtime.container import (
    ApplicationStatus,
    close_application_services,
    create_application_services,
    get_application_status,
)
from agent_tools.documents.markdown import create_markdown_tool
from agent_tools.config import SearchToolConfig
from agent_tools.rag import create_search_tools
from agent_tools.search import create_search_tool


def create_test_knowledge_runtime():
    """为组装测试创建显式配置的本地 Knowledge 服务。"""
    return create_knowledge_services(KnowledgeSettings())


class _FakeGraph:
    def __init__(self) -> None:
        self.context = None
        self.config = None
        self.version = None
        self.snapshot_values = {}
        self.state_config = None

    async def ainvoke(self, inputs, *, context, config):
        self.context = context
        return {"messages": list(inputs["messages"]), "config": config}

    async def astream_events(self, inputs, *, context, config, version):
        self.context = context
        self.config = config
        self.version = version
        yield {"event": "on_chat_model_stream", "data": {"inputs": inputs}}

    async def aget_state(self, config):
        self.state_config = config
        return SimpleNamespace(values=self.snapshot_values)


@pytest.mark.asyncio
async def test_agent_service_passes_injected_dependencies_to_graph() -> None:
    dependencies = AgentDependencies(
        config=AgentContext(),
        model_provider=lambda: object(),
        tools=(),
    )
    graph = _FakeGraph()
    service = AgentService(dependencies, graph)

    await service.invoke([], thread_id="user:test")

    assert graph.context is dependencies


@pytest.mark.asyncio
async def test_agent_service_stream_events_preserves_v1_streaming_contract() -> None:
    dependencies = AgentDependencies(
        config=AgentContext(recursion_limit=40),
        model_provider=lambda: object(),
        tools=(),
    )
    graph = _FakeGraph()
    service = AgentService(dependencies, graph)

    events = [
        event async for event in service.stream_events([], thread_id="user:stream")
    ]

    assert events[0]["event"] == "on_chat_model_stream"
    assert graph.context is dependencies
    assert graph.config == {
        "recursion_limit": 40,
        "configurable": {"thread_id": "user:stream"},
    }
    assert graph.version == "v2"


@pytest.mark.asyncio
async def test_agent_service_assigns_user_message_ids_at_shared_input_boundary() -> None:
    dependencies = AgentDependencies(
        config=AgentContext(),
        model_provider=lambda: object(),
        tools=(),
    )
    graph = _FakeGraph()
    service = AgentService(dependencies, graph)
    invoke_message = HumanMessage(content="普通调用")
    stream_message = HumanMessage(content="流式调用")

    invoke_result = await service.invoke(
        [invoke_message], thread_id="user:invoke-id"
    )
    stream_events = [
        event
        async for event in service.stream_events(
            [stream_message], thread_id="user:stream-id"
        )
    ]

    invoke_input = invoke_result["messages"][0]
    stream_input = stream_events[0]["data"]["inputs"]["messages"][0]
    assert invoke_input.id is not None
    assert stream_input.id is not None
    assert invoke_input.id != stream_input.id
    assert invoke_message.id is None
    assert stream_message.id is None


@pytest.mark.asyncio
async def test_agent_service_reads_persisted_usage_baseline() -> None:
    dependencies = AgentDependencies(
        config=AgentContext(),
        model_provider=lambda: object(),
        tools=(),
    )
    graph = _FakeGraph()
    graph.snapshot_values = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "estimated_cost_cny": 0.12,
        "llm_call_count": 4,
        "tool_run_count": 9,
        "tool_runs": [{"tool": "rag"}],
    }
    service = AgentService(dependencies, graph)

    snapshot = await service.get_usage_snapshot("user:restored")

    assert snapshot["total_tokens"] == 120
    assert snapshot["estimated_cost_cny"] == pytest.approx(0.12)
    assert snapshot["llm_call_count"] == 4
    assert snapshot["tool_run_count"] == 9
    assert graph.state_config == {"configurable": {"thread_id": "user:restored"}}


@pytest.mark.asyncio
async def test_rag_tool_uses_only_injected_retrieval_service() -> None:
    calls: list[tuple[str, int]] = []

    class FakeRetrievalService:
        async def search(self, query: str, *, top_k: int) -> RetrievalResult:
            calls.append((query, top_k))
            return RetrievalResult(
                query=query,
                chunks=(
                    RetrievedChunk(
                        content="正文",
                        source_file="report.pdf",
                        source_page=7,
                        chunk_id="chunk-7",
                    ),
                ),
                stage="fake",
            )

    service = FakeRetrievalService()
    rag_tool, _ = create_search_tools(
        retrieval_service=service,
        max_retries=0,
        timeout=1,
    )

    payload = json.loads(await rag_tool.ainvoke({"query": "  测试查询  "}))

    assert calls == [("测试查询", 3)]
    assert payload["ok"] is True
    assert payload["data"]["results"][0]["chunk_id"] == "chunk-7"
    assert payload["data"]["results"][0]["page"] == 7


@pytest.mark.asyncio
async def test_search_tool_uses_runtime_selected_client() -> None:
    requested_sizes: list[int] = []

    class FakeSearchClient:
        async def ainvoke(self, _query):
            return {"results": [{"title": "result", "url": "https://example.test"}]}

    search_tool = create_search_tool(
        client_provider=lambda size: (
            requested_sizes.append(size) or FakeSearchClient()
        ),
        max_results=7,
        api_key_configured=True,
        max_retries=0,
        timeout=1,
    )

    payload = json.loads(await search_tool.ainvoke({"query": "test"}))

    assert requested_sizes == [7]
    assert payload["ok"] is True
    assert payload["meta"]["max_results"] == 7
    assert "search_knowledge_base" not in search_tool.description
    assert "has_relevant_content" not in search_tool.description
    assert "知识检索" in search_tool.description


def test_artifact_tool_uses_runtime_selected_output_dir(tmp_path) -> None:
    markdown_tool = create_markdown_tool(output_dir=tmp_path)

    payload = markdown_tool.invoke(
        {
            "title": "runtime artifact",
            "sections": [{"heading": "section", "content": "body"}],
            "filename": "runtime-artifact",
            "mode": "overwrite",
        }
    )

    output_path = Path(payload["data"]["path"])
    assert output_path.parent == tmp_path
    assert output_path.read_text(encoding="utf-8").startswith("# runtime artifact")


@pytest.mark.asyncio
async def test_warmup_state_is_instance_scoped() -> None:
    class FakeRetrievalService:
        async def warmup(self) -> WarmupStatus:
            return WarmupStatus(ready=True, timings={"fake": 0.0})

    service = FakeRetrievalService()
    first = RagWarmupManager(lambda: service)
    second = RagWarmupManager(lambda: service)

    assert (await first.ensure_ready(1))["ready"] is True
    assert second.get_status()["warmup_status"]["state"] == "not_started"
    await first.close()
    await second.close()


@pytest.mark.asyncio
async def test_admin_composition_does_not_load_query_models(monkeypatch) -> None:
    runtime = create_test_knowledge_runtime()
    rag_service = runtime.rag

    async def inspect() -> dict[str, object]:
        return {"status": "knowledge_base_ready", "chunk_count": 3}

    monkeypatch.setattr(rag_service._knowledge_base, "inspect", inspect)
    monkeypatch.setattr(rag_service._chunk_corpus, "readiness",
                        lambda: {"ready": True, "state": "ready", "chunk_count": 3})
    try:
        health = await rag_service.health()

        assert health.ready is True
        assert health.details["knowledge_base"]["chunk_count"] == 3
        assert not hasattr(rag_service, "_admin_service")
        assert rag_service._vector_retriever._collection is None
        assert rag_service._reranker._model is None
        assert runtime._resources._embedding_provider is None
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_unfinished_corpus_blocks_all_reads_before_models_or_cache(tmp_path, monkeypatch):
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter

    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    store.write([KnowledgeDocument("partial", metadata={"chunk_id": "id"})],
                batch_label="test", global_offset=0)
    runtime = create_test_knowledge_runtime()
    rag = runtime.rag
    monkeypatch.setattr(rag._chunk_corpus, "_store", store)

    async def unexpected_chroma():
        pytest.fail("未就绪库不应访问Chroma")

    monkeypatch.setattr(rag._knowledge_base, "inspect", unexpected_chroma)
    try:
        for call in (
            lambda: rag.search("query"), lambda: rag.evaluation_search("query"),
            rag.warmup, rag.ensure_ready, lambda: rag.read_chunks(limit=1),
            lambda: rag.get_chunks_by_ids(["id"]), lambda: rag.read_table_evidence("id"),
        ):
            with pytest.raises(KnowledgeNotReadyError, match="building"):
                await call()
        health = await rag.health()
        assert not health.ready and health.state == "chunk_store_building"
        assert runtime._resources._embedding_provider is None
        assert rag._vector_retriever._collection is None
        assert rag._reranker._model is None
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_sqlite_read_failure_is_visible_in_readiness(tmp_path, monkeypatch):
    from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter

    path = tmp_path / "broken.sqlite3"
    path.write_bytes(b"invalid sqlite fixture")
    runtime = create_test_knowledge_runtime()
    monkeypatch.setattr(runtime.rag._chunk_corpus, "_store",
                        SQLiteChunkStoreAdapter(database_path=str(path)))
    try:
        health = await runtime.rag.health()
        assert not health.ready and health.state == "chunk_store_error"
        assert health.details["chunk_store"]["error_type"] == "DatabaseError"
        assert runtime._resources._embedding_provider is None
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_readiness_reports_index_count_mismatch_without_models(monkeypatch):
    runtime = create_test_knowledge_runtime()

    async def inspect():
        return {"status": "knowledge_base_ready", "chunk_count": 2}

    monkeypatch.setattr(runtime.rag._knowledge_base, "inspect", inspect)
    monkeypatch.setattr(runtime.rag._chunk_corpus, "readiness",
                        lambda: {"ready": True, "state": "ready", "chunk_count": 3})
    try:
        health = await runtime.rag.health()
        assert not health.ready and health.state == "index_count_mismatch"
        assert runtime._resources._embedding_provider is None
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_local_composition_exposes_two_direct_services() -> None:
    runtime = create_test_knowledge_runtime()

    assert runtime.rag is not runtime.ingestion
    assert hasattr(runtime.rag, "search")
    assert hasattr(runtime.rag, "health")
    assert not hasattr(runtime.rag, "ingest")
    assert hasattr(runtime.ingestion, "ingest")
    assert not hasattr(runtime.ingestion, "search")
    assert not hasattr(runtime.ingestion, "health")
    assert not hasattr(runtime, "operations")
    assert not hasattr(runtime, "get_retrieval_service")
    assert not hasattr(runtime, "get_evaluation_retrieval_service")
    assert not hasattr(runtime, "get_admin_service")
    assert not hasattr(runtime, "get_ingestion_service")
    await runtime.close()


@pytest.mark.asyncio
async def test_ingestion_composition_does_not_load_rag_query_models() -> None:
    runtime = create_test_knowledge_runtime()

    assert isinstance(runtime.ingestion, IngestionPipeline)
    assert not hasattr(runtime.ingestion, "_get_ingestion_pipeline")
    assert runtime.rag._bm25_retriever is not None
    assert runtime.rag._vector_retriever is not None
    assert runtime.rag._vector_retriever._collection is None
    assert runtime.rag._reranker._model is None
    assert runtime._resources._embedding_provider is None
    await runtime.close()


def test_runtime_selects_model_and_tool_catalog(monkeypatch) -> None:
    monkeypatch.setattr(container.settings.llm, "model", "provider/model")
    monkeypatch.setattr(container.settings.llm, "llm_context_window_tokens", 8192)
    monkeypatch.setattr(container.settings.llm, "llm_max_tokens", 1024)
    monkeypatch.setattr(
        container,
        "load_chat_model",
        lambda model_ref: ("model", model_ref),
    )

    runtime = create_test_knowledge_runtime()
    dependencies = container._compose_agent_dependencies(
        AgentContext(),
        runtime.rag,
    )

    assert dependencies.resolve_model() == ("model", "provider/model")
    assert dependencies.model_ref == "provider/model"
    assert dependencies.model_context_window_tokens == 8192
    assert dependencies.reserved_completion_tokens == 1024
    assert [tool.name for tool in dependencies.tools] == [
        "search",
        "make_excel_table",
        "search_knowledge_base",
        "search_document_knowledge",
        "read_internal_evidence",
        "docx_tool",
        "md_tool",
    ]
    assert dependencies.tool_names_for(ToolCapability.KNOWLEDGE_RETRIEVAL)==frozenset({
        "search_knowledge_base", "search_document_knowledge"})
    assert dependencies.tool_names_for(ToolCapability.EVIDENCE_READING) == frozenset({
        "read_internal_evidence"})
    assert dependencies.knowledge_tool_names() == frozenset({
        "search_knowledge_base", "search_document_knowledge", "read_internal_evidence"})
    asyncio.run(runtime.close())


def test_runtime_rejects_model_window_without_input_capacity(monkeypatch) -> None:
    monkeypatch.setattr(container.settings.llm, "llm_context_window_tokens", 9216)
    monkeypatch.setattr(container.settings.llm, "llm_max_tokens", 8192)

    runtime = create_test_knowledge_runtime()
    try:
        with pytest.raises(ValueError, match="输出预留与安全余量"):
            container._compose_agent_dependencies(
                AgentContext(context_safety_margin_tokens=1024),
                runtime.rag,
            )
    finally:
        asyncio.run(runtime.close())


def test_runtime_does_not_create_or_inject_disabled_web_search(monkeypatch) -> None:
    def fail_search_factory(**_kwargs):
        pytest.fail("禁用 Web 搜索时不应创建搜索工具")

    monkeypatch.setattr(container, "create_search_tool", fail_search_factory)
    runtime = create_test_knowledge_runtime()
    try:
        dependencies = container._compose_agent_dependencies(
            AgentContext(enable_web_search=False),
            runtime.rag,
        )
    finally:
        asyncio.run(runtime.close())

    assert "search" not in {tool.name for tool in dependencies.tools}
    assert dependencies.tool_names_for(ToolCapability.WEB_SEARCH) == frozenset()


def test_model_and_search_adapter_settings_own_their_environment(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MODEL", "provider/env-model")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.4")
    monkeypatch.setenv("LLM_CONTEXT_WINDOW_TOKENS", "8192")
    monkeypatch.setenv("MAX_SEARCH_RESULTS", "7")

    model_settings = LLMConfig()
    search_settings = SearchToolConfig()

    assert model_settings.model == "provider/env-model"
    assert model_settings.llm_temperature == 0.4
    assert model_settings.llm_context_window_tokens == 8192
    assert search_settings.max_search_results == 7


def test_global_settings_do_not_duplicate_agent_behavior_context() -> None:
    global_settings = Settings()

    assert not hasattr(global_settings, "runtime")
    assert not hasattr(global_settings, "core")


def test_conversation_persistence_configuration_has_one_environment_loader() -> None:
    config = load_conversation_persistence_config(
        {
            "CHECKPOINT_BACKEND": "POSTGRES",
            "CHECKPOINT_DB_PATH": "./custom/checkpoints.sqlite3",
        }
    )
    defaults = load_conversation_persistence_config({})

    assert config == ConversationPersistenceConfig(
        checkpoint_backend="postgres",
        checkpoint_db_path="./custom/checkpoints.sqlite3",
    )
    assert defaults == ConversationPersistenceConfig(
        checkpoint_backend="sqlite",
        checkpoint_db_path="./data/agent-state/agent_checkpoints.sqlite3",
    )


@pytest.mark.parametrize(
    ("requested", "effective", "ready"),
    [
        ("sqlite", "sqlite", True),
        ("sqlite", "memory", False),
        ("postgres", "postgres", True),
        ("postgres", "memory", False),
        ("memory", "memory", True),
        ("none", "none", True),
    ],
)
def test_readiness_requires_the_selected_checkpoint_backend(
    requested: str,
    effective: str,
    ready: bool,
) -> None:
    status = ApplicationStatus(
        agent_initialized=True,
        requested_checkpoint_backend=requested,
        checkpoint_backend=effective,
    )

    assert status.ready is ready


def test_runtime_status_normalizes_checkpoint_backend_aliases() -> None:
    services = SimpleNamespace(
        agent=SimpleNamespace(initialized=True),
        conversation_persistence=ConversationPersistenceConfig(
            checkpoint_backend="postgresql"
        ),
        effective_checkpoint_backend="postgres",
    )

    status = get_application_status(services)

    assert status.requested_checkpoint_backend == "postgres"
    assert status.ready is True


def test_application_entrypoints_use_the_shared_persistence_loader() -> None:
    project_root = Path(__file__).parent.parent
    api_source = (project_root / "api" / "dependencies.py").read_text(encoding="utf-8")
    streamlit_source = (project_root / "entrypoints" / "streamlit_app.py").read_text(
        encoding="utf-8"
    )

    for source in (api_source, streamlit_source):
        assert "load_conversation_persistence_config()" in source
        assert 'checkpoint_backend="sqlite"' not in source
        assert 'checkpoint_backend="postgres"' not in source


def test_docker_build_and_dev_mount_include_agent_tools() -> None:
    project_root = Path(__file__).parent.parent
    dockerfile = (project_root / "Dockerfile").read_text(encoding="utf-8")
    dev_compose = yaml.safe_load(
        (project_root / "docker-compose.dev.yml").read_text(encoding="utf-8")
    )

    assert "COPY --chown=app:app agent_tools ./agent_tools" in dockerfile
    for service_name in ("agent-app", "eval-runner"):
        volumes = dev_compose["services"][service_name]["volumes"]
        assert any(
            volume.get("source") == "./agent_tools"
            and volume.get("target") == "/app/agent_tools"
            for volume in volumes
            if isinstance(volume, dict)
        )


def test_agent_dependencies_manage_an_immutable_capability_catalog() -> None:
    dependencies = AgentDependencies(
        config=AgentContext(),
        model_provider=lambda: object(),
        tools=[
            SimpleNamespace(name="search"),
            SimpleNamespace(name="search_knowledge_base"),
        ],
        tool_capabilities={
            "search": frozenset({ToolCapability.WEB_SEARCH}),
            "search_knowledge_base": frozenset(
                {ToolCapability.KNOWLEDGE_RETRIEVAL}
            ),
        },
    )

    active, active_names = dependencies.active_tools()

    assert isinstance(dependencies.tools, tuple)
    assert [tool.name for tool in active] == ["search", "search_knowledge_base"]
    assert active_names == frozenset({"search", "search_knowledge_base"})
    assert dependencies.tool_names_for(ToolCapability.WEB_SEARCH) == frozenset(
        {"search"}
    )


def test_agent_dependencies_reject_duplicate_or_unnamed_tools() -> None:
    with pytest.raises(ValueError, match="不能重复"):
        AgentDependencies(
            config=AgentContext(),
            model_provider=lambda: object(),
            tools=[SimpleNamespace(name="same"), SimpleNamespace(name="same")],
        )

    with pytest.raises(ValueError, match="非空 name"):
        AgentDependencies(
            config=AgentContext(),
            model_provider=lambda: object(),
            tools=[SimpleNamespace(name="")],
        )


@pytest.mark.asyncio
async def test_checkpointer_lifecycle_is_instance_scoped() -> None:
    first = CheckpointerFactory()
    second = CheckpointerFactory()
    config = ConversationPersistenceConfig(checkpoint_backend="memory")

    first_checkpointer = await first.create(config)
    second_checkpointer = await second.create(config)

    assert first_checkpointer is not second_checkpointer
    assert first.effective_backend(first_checkpointer) == "memory"
    assert second.effective_backend(second_checkpointer) == "memory"

    await first.close()

    assert first.effective_backend(first_checkpointer) == "unknown"
    assert second.effective_backend(second_checkpointer) == "memory"
    await second.close()


@pytest.mark.asyncio
async def test_postgres_missing_dependencies_never_falls_back_to_memory(
    monkeypatch,
) -> None:
    monkeypatch.setattr(checkpointer_factory_module, "AsyncPostgresSaver", None)
    factory = CheckpointerFactory()

    with pytest.raises(
        ConversationPersistenceInitializationError,
        match="已禁止降级到 MemorySaver",
    ):
        await factory.create(
            ConversationPersistenceConfig(
                checkpoint_backend="postgres",
                postgres_db_url="postgresql://configured-but-not-used",
            )
        )

    assert factory._instances == {}


@pytest.mark.asyncio
async def test_postgres_missing_connection_string_stops_startup() -> None:
    factory = CheckpointerFactory()

    with pytest.raises(
        ConversationPersistenceInitializationError,
        match="POSTGRES_DB_URL 未配置",
    ):
        await factory.create(
            ConversationPersistenceConfig(checkpoint_backend="postgres")
        )

    assert factory._instances == {}


@pytest.mark.asyncio
async def test_application_services_report_effective_backend(monkeypatch) -> None:
    monkeypatch.setenv("RAG_RUNTIME_MODE", "remote")
    monkeypatch.setenv("KNOWLEDGE_SERVICE_URL", "http://knowledge.test")
    dependencies = AgentDependencies(
        config=AgentContext(),
        model_provider=lambda: object(),
        tools=(),
    )
    monkeypatch.setattr(
        container,
        "_compose_agent_dependencies",
        lambda _context, _rag_service: dependencies,
    )

    services = await create_application_services(
        agent_context=dependencies.config,
        conversation_config=ConversationPersistenceConfig(checkpoint_backend="memory"),
    )

    assert get_application_status(services).checkpoint_backend == "memory"
    await close_application_services(services)


def test_agent_and_rag_adapter_have_no_runtime_service_locator_imports() -> None:
    package_root = Path(container.__file__).parent.parent
    project_root = package_root.parent
    agent_nodes = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (package_root / "agent" / "workflow" / "nodes").glob("*.py")
    )
    rag_adapter = (project_root / "agent_tools" / "rag.py").read_text(
        encoding="utf-8"
    )
    mcp_adapter = (project_root / "mcp_service" / "rag_tools.py").read_text(
        encoding="utf-8"
    )
    application_runtime = (package_root / "runtime" / "container.py").read_text(
        encoding="utf-8"
    )

    assert "react_agent.utils.llm" not in agent_nodes
    assert "agent_tools" not in agent_nodes
    assert "create_configured_rag_runtime" not in rag_adapter
    assert "create_configured_rag_runtime" not in mcp_adapter
    assert "get_rag_runtime_profile" not in application_runtime


def test_rag_service_exposes_direct_business_capabilities() -> None:
    public_members = RagService.__dict__

    assert "search" in public_members
    assert "ensure_ready" in public_members
    assert "close" in public_members
    assert "get_retrieval_service" not in public_members
    assert "get_admin_service" not in public_members
    assert "ingest" not in public_members


def test_rag_and_ingestion_service_contracts_are_disjoint() -> None:
    rag_members = RagService.__dict__
    ingestion_members = IngestionService.__dict__

    assert "search" in rag_members
    assert "evaluation_search" in rag_members
    assert "ingest" not in rag_members
    assert "ingest" in ingestion_members
    assert "search" not in ingestion_members


def test_legacy_agent_stream_and_chat_router_are_removed() -> None:
    package_root = Path(container.__file__).parent.parent
    project_root = package_root.parent
    api_main = (project_root / "api" / "main.py").read_text(encoding="utf-8")

    assert "stream" not in AgentService.__dict__
    assert "api.routes.chat" not in api_main
    assert "include_router(chat_router)" not in api_main
    assert not (project_root / "api" / "routes" / "chat.py").exists()
