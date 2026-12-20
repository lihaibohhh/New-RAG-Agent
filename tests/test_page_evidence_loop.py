"""图表目录、受控原图、目标行与Agent工具的离线闭环。"""

from dataclasses import replace
from io import BytesIO
import json

import httpx
import pytest
from PIL import Image
from asgi_lifespan import LifespanManager
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from knowledge.client import HttpRagService
from knowledge.contracts import KnowledgeValidationError
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.ingestion.document_processing import (
    BlockInfo,
    DocumentProcessor,
    FigureBlock,
    JsonDocumentStore,
    ParsedDocument,
    RelatedContext,
    SourceRegion,
    TableBlock,
    TableCell,
    TextBlock,
    to_parse_result,
)
from knowledge.ingestion.parsing import parse_result_to_documents
from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader
from knowledge.server import create_app
from knowledge.settings import KnowledgeServiceSettings
from react_agent.agent.config import AgentContext
from react_agent.agent.tool_flow.execution import _apply_tool_call_budgets
from tests.test_knowledge_server import FakeServices


def setup(tmp_path):
    store = JsonDocumentStore(tmp_path / "evidence")
    raw = BytesIO()
    Image.new("RGB", (30, 30), "blue").save(raw, format="PNG")
    asset = store.save_asset(raw.getvalue(), media_type="image/png")

    def info(identifier, page=1, **kwargs):
        return BlockInfo(
            identifier, "doc", (SourceRegion(page, (0.1, 0.1, 0.9, 0.9)),), **kwargs
        )

    doc = ParsedDocument(
        "doc",
        "report.pdf",
        "fake",
        (
            TextBlock(info("anchor"), "2024年电网情况与图表见本页。"),
            TextBlock(info("table_title", role="caption"), "美国电网停电情况表"),
            TableBlock(
                info(
                    "table",
                    quality_state="uncertain",
                    quality_reasons=("table_headers_unconfirmed",),
                ),
                3,
                2,
                (
                    TableCell(0, 1, 0, 1, "年份", column_header=True),
                    TableCell(0, 1, 1, 2, "SAIDI（分钟）", column_header=True),
                    TableCell(1, 2, 0, 1, "2024"),
                    TableCell(1, 2, 1, 2, "662.6"),
                    TableCell(2, 3, 0, 1, "2025"),
                    TableCell(2, 3, 1, 2, "700.1"),
                ),
                context=RelatedContext(title_ids=("table_title",)),
            ),
            TextBlock(info("res_title", role="caption"), "中国住宅竣工面积及同比变化"),
            FigureBlock(
                info("residential"),
                asset,
                context=RelatedContext(title_ids=("res_title",)),
            ),
            TextBlock(
                info("house_title", role="caption"), "中国房屋竣工面积及同比变化"
            ),
            FigureBlock(
                info("house"), asset, context=RelatedContext(title_ids=("house_title",))
            ),
            FigureBlock(info("foreign_page", page=2), asset),
            FigureBlock(info("excluded", quality_state="excluded"), asset),
        ),
        page_count=2,
    )
    store.save(doc)
    result = to_parse_result(
        DocumentProcessor(count_tokens=len, max_tokens=448).process(doc)
    )
    documents = parse_result_to_documents(result, original_path="report.pdf")
    chunks = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    chunks.write(documents, batch_label="fake", global_offset=0)
    chunks.finish_ingestion(success=True)
    anchor = next(
        d.metadata.chunk_id
        for d in documents
        if '"anchor"' in d.metadata["block_ids_json"]
    )
    return (
        store,
        doc,
        chunks,
        anchor,
        PageEvidenceReader(corpus=chunks, root=store.root),
        TableEvidenceReader(corpus=chunks, root=store.root),
    )


@pytest.mark.asyncio
async def test_noise_marker_hides_catalog_item_and_prevents_image_fetch(tmp_path):
    store, doc, _, anchor, pages, _ = setup(tmp_path)
    blocks = tuple(replace(b, info=replace(b.info, issues=("figure_noise:explicit_non_content",)))
                   if b.info.block_id == "residential" else b for b in doc.blocks)
    store.save(replace(doc, blocks=blocks))
    assert "residential" not in {i.block_id for i in await pages.list(anchor)}
    with pytest.raises(KnowledgeValidationError):
        await pages.figure(anchor, "residential")
    assert "house" in {i.block_id for i in await pages.list(anchor)}


@pytest.mark.asyncio
async def test_same_page_catalog_includes_uncertain_table_and_distinct_titles(tmp_path):
    _, _, _, anchor, pages, tables = setup(tmp_path)
    items = await pages.list(anchor)
    assert {i.block_id for i in items} == {"table", "residential", "house"}
    assert {i.title for i in items if i.kind == "figure"} == {
        "中国住宅竣工面积及同比变化",
        "中国房屋竣工面积及同比变化",
    }
    # 旧邻接读取的授权范围不扩大；显式页内读取才能读取未邻接的表。
    with pytest.raises(KnowledgeValidationError):
        await tables.read(anchor, table_block_id="table")
    (table,) = await tables.read(
        anchor, table_block_id="table", page_scope=True, row_query="2024"
    )
    assert "662.6" in table.content and "700.1" not in table.content
    assert "SAIDI" in table.content and "分钟" in table.content
    assert table.truncated and table.next_row_start is None
    assert "table_relations_unconfirmed" in table.issues
    assert (
        await tables.read(
            anchor, table_block_id="table", page_scope=True, row_query="不存在的年份"
        )
        == ()
    )


@pytest.mark.asyncio
async def test_noncontiguous_selected_rows_never_claim_complete_table(tmp_path):
    store, doc, _, anchor, _, tables = setup(tmp_path)
    table = next(b for b in doc.blocks if b.kind == "table")
    cells = (
        *table.cells[:2],
        TableCell(1, 2, 0, 1, "目标A"),
        TableCell(1, 2, 1, 2, "10"),
        TableCell(2, 3, 0, 1, "其他"),
        TableCell(2, 3, 1, 2, "20"),
        TableCell(3, 4, 0, 1, "目标B"),
        TableCell(3, 4, 1, 2, "30"),
    )
    store.save(
        replace(
            doc,
            blocks=tuple(
                replace(b, row_count=4, cells=cells) if b is table else b
                for b in doc.blocks
            ),
        )
    )
    (result,) = await tables.read(
        anchor, table_block_id="table", page_scope=True, row_query="目标"
    )
    assert result.truncated and result.next_row_start is None
    assert (
        "其他" not in result.content
        and "目标A" in result.content
        and "目标B" in result.content
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "identifier", ["foreign_page", "excluded", "../outside", "missing"]
)
async def test_figure_cannot_cross_anchor_pages_or_quarantine(tmp_path, identifier):
    _, _, _, anchor, pages, _ = setup(tmp_path)
    with pytest.raises(KnowledgeValidationError):
        await pages.figure(anchor, identifier)


@pytest.mark.asyncio
async def test_asset_hash_and_source_mismatch_fail_closed(tmp_path):
    store, doc, _, anchor, pages, _ = setup(tmp_path)
    figure = await pages.figure(anchor, "residential")
    assert "image_base64" not in repr(figure)
    asset = next(b.asset for b in doc.blocks if b.info.block_id == "residential")
    (store.root / asset.storage_key).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="指纹"):
        await pages.figure(anchor, "residential")
    store.save(replace(doc, source_file="other.pdf"))
    with pytest.raises(ValueError, match="来源"):
        await pages.list(anchor)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,expected", [
    ("图中没有坐标轴，因此无法确认左右轴及单位。", True),
    ("柱形表示销售额，左轴单位为亿元。", False),
])
async def test_explicit_evidence_gap_conservatively_normalizes_model_flag(tmp_path, answer, expected):
    _, _, _, anchor, pages, _ = setup(tmp_path)
    evidence = await pages.figure(anchor, "residential")

    def model(request):
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"answer": answer, "uncertain": False, "uncertainties": []})}}]})

    reader = FigureQuestionReader(FigureReaderConfig(
        enabled=True, api_key="fake-secret", base_url="https://vision.test",
    ), transport=httpx.MockTransport(model))
    result, metadata = await reader.read(evidence, "坐标轴及单位是什么？")
    assert result["uncertain"] is expected
    assert metadata["model_uncertain"] is False
    assert metadata["uncertainty_normalized"] is expected
    if expected:
        assert result["uncertainties"] and "无法确认" in result["uncertainties"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
async def test_http_auth_tool_visual_input_and_no_image_in_checkpoint_payload(tmp_path, deferred):
    store, document, _, anchor, pages, tables = setup(tmp_path)
    if deferred:
        import fitz

        path = tmp_path / "report.pdf"
        with fitz.open() as pdf:
            pdf.new_page().draw_rect(fitz.Rect(0, 0, 300, 300), fill=(0, 0, 1))
            pdf.new_page()
            pdf.save(path)
        source = store.reference_source_pdf(path)
        store.save(replace(document, source_pdf=source, blocks=tuple(
            replace(b, asset=store.reference_crop(
                str(path), b.info.regions[0].page, b.info.regions[0].bbox,
            )) if isinstance(b, FigureBlock) else b for b in document.blocks)))
    services = FakeServices()
    services.rag.list_page_evidence = pages.list
    services.rag.read_figure_evidence = pages.figure
    services.rag.read_table_evidence = tables.read
    app = create_app(
        runtime_factory=lambda: services,
        service_settings=KnowledgeServiceSettings(api_key="fake-key"),
    )
    calls = []

    def model(request):
        data = json.loads(request.content)
        calls.append(data)
        assert data["messages"][1]["content"][1]["image_url"]["url"].startswith(
            "data:image/png;base64,"
        )
        assert "住宅竣工" in data["messages"][1]["content"][0]["text"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "住宅竣工面积柱形对应左轴，单位万平方米；同比线对应右轴，单位百分比。",
                                    "uncertain": False,
                                    "uncertainties": [],
                                },
                                ensure_ascii=False,
                            )
                        },
                    }
                ],
                "usage": {"total_tokens": 50},
            },
        )

    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            for endpoint in ("page-evidence", "figure-evidence"):
                assert (
                    await client.post(
                        "/api/v1/" + endpoint, json={"anchor_chunk_id": anchor}
                    )
                ).status_code == 401
        service = HttpRagService(
            base_url="http://test", api_key="fake-key", transport=transport
        )
        try:
            tool = create_evidence_tool(
                retrieval_service=service,
                vision_reader=FigureQuestionReader(
                    FigureReaderConfig(
                        enabled=True,
                        api_key="fake-secret",
                        base_url="https://vision.test",
                    ),
                    transport=httpx.MockTransport(model),
                ),
            )
            catalog = await tool.ainvoke({"anchor_chunk_id": anchor})
            assert {i["block_id"] for i in catalog["data"]["items"]} == {
                "table",
                "house",
                "residential",
            }
            result = await tool.ainvoke(
                {
                    "anchor_chunk_id": anchor,
                    "action": "figure",
                    "block_id": "residential",
                    "query": "住宅竣工图的轴和单位？",
                }
            )
            assert result["ok"] and len(calls) == 1
            encoded = json.dumps(result, ensure_ascii=False)
            assert "base64" not in encoded and "fake-secret" not in encoded
            assert result["data"]["results"][0]["source_pages"] == (1,)
            assert result["meta"]["vision"]["usage"]["total_tokens"] == 50
            # LangGraph实际保存的ToolMessage正文只含文字和来源。
            from langgraph.checkpoint.memory import MemorySaver
            from langgraph.graph import StateGraph, MessagesState, START, END

            graph = StateGraph(MessagesState)
            graph.add_node(
                "record",
                lambda state: {
                    "messages": [
                        ToolMessage(
                            content=encoded, tool_call_id="read", name=tool.name
                        )
                    ]
                },
            )
            graph.add_edge(START, "record")
            graph.add_edge("record", END)
            compiled = graph.compile(checkpointer=MemorySaver())
            config = {"configurable": {"thread_id": "offline:figure"}}
            await compiled.ainvoke(
                {
                    "messages": [
                        HumanMessage(content="看图"),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "read",
                                    "name": tool.name,
                                    "args": {"anchor_chunk_id": anchor},
                                }
                            ],
                        ),
                    ]
                },
                config,
            )
            saved = await compiled.aget_state(config)
            assert "base64" not in saved.values["messages"][-1].content
        finally:
            await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["http", "truncated", "schema", "disabled"])
async def test_vision_failure_returns_no_provider_body_or_raw_image(tmp_path, failure, monkeypatch):
    monkeypatch.delenv("FIGURE_READER_ENABLED", raising=False)
    _, _, _, anchor, pages, tables = setup(tmp_path)
    from types import SimpleNamespace

    calls = []

    def handler(request):
        calls.append(1)
        if failure == "http":
            return httpx.Response(401, text="provider-private-secret")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length" if failure == "truncated" else "stop",
                        "message": {"content": "{}"},
                    }
                ]
            },
        )

    service = SimpleNamespace(
        read_figure_evidence=pages.figure,
        read_table_evidence=tables.read,
        list_page_evidence=pages.list,
    )
    tool = create_evidence_tool(
        retrieval_service=service,
        vision_reader=FigureQuestionReader(
            FigureReaderConfig(enabled=failure != "disabled", api_key="fake-key"),
            transport=httpx.MockTransport(handler),
        ),
    )
    result = await tool.ainvoke(
        {
            "anchor_chunk_id": anchor,
            "action": "figure",
            "block_id": "residential",
            "query": "单位？",
        }
    )
    assert not result["ok"] and "provider-private-secret" not in json.dumps(result)
    assert len(calls) == (0 if failure == "disabled" else 1)


def test_evidence_calls_do_not_use_rag_budget_but_deduplicate_by_target_question():
    base = {
        "name": "read_internal_evidence",
        "id": "a",
        "args": {
            "anchor_chunk_id": "c",
            "action": "figure",
            "block_id": "f",
            "query": "颜色？",
        },
    }
    allowed, blocked = _apply_tool_call_budgets(
        [base, {**base, "id": "b"}],
        messages=[],
        attempted_rag=AgentContext().rag_call_limit,
        attempted_search=0,
        attempted_total=0,
        config=AgentContext(),
        retrieval_tool_names=frozenset(),
        search_tool_names=frozenset(),
    )
    assert len(allowed) == 1 and blocked[0][1] == "DUPLICATE_TOOL_QUERY"


def test_catalog_is_bounded_without_turning_titles_into_content_evidence():
    from react_agent.agent.tool_flow.execution import (
        bound_tool_payload,
        decode_retrieval_outcome,
    )

    payload = {
        "ok": True,
        "data": {
            "items": [{"block_id": str(i), "title": "图题" * 100} for i in range(32)]
        },
        "meta": {"result_kind": "evidence_catalog"},
    }
    encoded = bound_tool_payload(json.dumps(payload, ensure_ascii=False), 600)
    result = json.loads(encoded)
    assert result["meta"]["truncated"] and 0 < len(result["data"]["items"]) < 32
    assert decode_retrieval_outcome(encoded) is None


@pytest.mark.asyncio
async def test_missing_figure_target_requires_explicit_catalog_without_calling_model(tmp_path):
    from types import SimpleNamespace

    _, _, _, anchor, pages, tables = setup(tmp_path)

    def forbidden(request):
        raise AssertionError("不能未选图就调用模型")

    service = SimpleNamespace(
        list_page_evidence=pages.list,
        read_figure_evidence=pages.figure,
        read_table_evidence=tables.read,
    )
    tool = create_evidence_tool(
        retrieval_service=service,
        vision_reader=FigureQuestionReader(
            FigureReaderConfig(enabled=True, api_key="fake-key"),
            transport=httpx.MockTransport(forbidden),
        ),
    )
    result = await tool.ainvoke(
        {"anchor_chunk_id": anchor, "action": "figure", "query": "图中单位？"}
    )
    assert not result["ok"] and result["error"]["code"] == "BAD_INPUT"
    result = await tool.ainvoke({"anchor_chunk_id": anchor, "action": "list"})
    assert result["ok"] and result["meta"]["result_kind"] == "evidence_catalog"
    assert result["data"]["items"] and "results" not in result["data"]


@pytest.mark.asyncio
async def test_agent_graph_can_choose_catalog_then_target_row_with_real_tool_nodes(
    tmp_path,
):
    from types import SimpleNamespace
    from langgraph.checkpoint.memory import MemorySaver
    from react_agent.agent.contracts.dependencies import (
        AgentDependencies,
        ToolCapability,
    )
    from react_agent.agent.workflow.graph import build_base_graph

    store, doc, chunks, anchor, pages, tables = setup(tmp_path)
    service = SimpleNamespace(
        list_page_evidence=pages.list,
        read_figure_evidence=pages.figure,
        read_table_evidence=tables.read,
    )
    tool = create_evidence_tool(
        retrieval_service=service,
        vision_reader=FigureQuestionReader(FigureReaderConfig()),
    )

    class Model:
        calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "list",
                            "name": tool.name,
                            "args": {"anchor_chunk_id": anchor},
                        }
                    ],
                )
            if self.calls == 2:
                assert any(
                    "美国电网停电情况表"
                    in str(m.get("content") if isinstance(m, dict) else m.content)
                    for m in messages
                )
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "row",
                            "name": tool.name,
                            "args": {
                                "anchor_chunk_id": anchor,
                                "action": "table",
                                "block_id": "table",
                                "row_query": "2024",
                            },
                        }
                    ],
                )
            assert any(
                "662.6" in str(m.get("content") if isinstance(m, dict) else m.content)
                and "分钟"
                in str(m.get("content") if isinstance(m, dict) else m.content)
                for m in messages
            )
            return AIMessage(content="2024年SAIDI为662.6分钟。[report.pdf 第1页]")

    model = Model()
    deps = AgentDependencies(
        config=AgentContext(enable_web_search=False),
        model_provider=lambda: model,
        tools=(tool,),
        tool_capabilities={tool.name: frozenset({ToolCapability.EVIDENCE_READING})},
        chunk_reader=chunks.get_chunks_by_ids,
    )
    graph = build_base_graph().compile(checkpointer=MemorySaver())
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="核对2024年原始表格读数")]},
        context=deps,
        config={"configurable": {"thread_id": "offline:target-row"}},
    )
    assert "662.6" in result["messages"][-1].content and model.calls == 3


def test_invalid_figure_transport_payload_does_not_echo_image_data():
    from knowledge.transport import figure_evidence_from_payload, TransportPayloadError

    with pytest.raises(TransportPayloadError) as error:
        figure_evidence_from_payload({"item": {"image_base64": "sensitive-image-data"}})
    assert "sensitive-image-data" not in str(error.value)
