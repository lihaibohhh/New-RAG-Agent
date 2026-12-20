"""原始结构到HTTP读表、临时模型输入及Checkpoint隔离的闭环回归。"""

from dataclasses import replace
import json

import httpx
import pytest
from asgi_lifespan import LifespanManager
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from agent_tools.contracts.table_evidence import table_evidence_item
from agent_tools.config import FigureReaderConfig
from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
from agent_tools.rag import create_search_tools
from knowledge.client import HttpRagService
from knowledge.contracts import KnowledgeValidationError, RetrievalResult, RetrievedChunk
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.ingestion.document_processing import (
    BlockInfo, DocumentProcessor, FigureBlock, JsonDocumentStore, ParsedDocument,
    SourceRegion, TableBlock, TableCell, TextBlock, to_parse_result,
)
from knowledge.ingestion.parsing import parse_result_to_documents
from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader
from knowledge.server import create_app
from knowledge.settings import KnowledgeServiceSettings
from react_agent.agent.context_management.neighbors import expand_neighbor_context
from react_agent.agent.context_management.projection import project_tool_content
from react_agent.agent.tool_flow import bound_tool_payload
from react_agent.agent.tool_flow.execution import _apply_tool_call_budgets
from react_agent.agent.config import AgentContext
from react_agent.agent.workflow.graph import build_base_graph
from tests.test_chunk_lookup_and_neighbors import dependencies, state_with, NAME
from tests.test_knowledge_server import FakeServices


def info(identifier, *, role="body", page=1, issues=()):
    return BlockInfo(identifier, "doc", (SourceRegion(page, (.1, .1, .9, .9)),),
                     role=role, issues=issues)


def raw_document(rows=3):
    cells = [TableCell(0, 1, 0, 1, "主体", column_header=True),
             TableCell(0, 1, 1, 2, "资产", column_header=True)]
    for row in range(1, rows + 1):
        cells.extend([TableCell(row, row + 1, 0, 1, f"主体{row}"),
                      TableCell(row, row + 1, 1, 2, f"{row}23.45")])
    return ParsedDocument("doc", "report.pdf", "fake", (
        TextBlock(info("before"), "行业情况与主要主体的财务数据见下表。"),
        TableBlock(info("table"), rows + 1, 2, tuple(cells)),
        TextBlock(info("after"), "以上数据需要结合期间和单位理解。"),
    ), page_count=2)


def ingest(tmp_path, document=None):
    document = document or raw_document()
    evidence = JsonDocumentStore(tmp_path / "evidence")
    evidence.save(document)
    result = to_parse_result(DocumentProcessor(count_tokens=len, max_tokens=160).process(document))
    documents = parse_result_to_documents(result, original_path="report.pdf")
    chunks = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    chunks.write(documents, batch_label="test", global_offset=0)
    chunks.finish_ingestion(success=True)
    reader = TableEvidenceReader(corpus=chunks, root=evidence.root)
    return documents, chunks, evidence, reader


def test_raw_boundaries_restore_text_neighbors_and_attach_only_immediate_table(tmp_path):
    document = raw_document()
    document = replace(document, blocks=(
        TextBlock(info("long"), "连续正文" * 100), *document.blocks,
        FigureBlock(info("image")), TextBlock(info("isolated"), "不能跨过图片"),
        TextBlock(info("heading", role="heading"), "新章节"),
        TextBlock(info("new"), "新的正文"),
    ))
    documents, *_ = ingest(tmp_path, document)
    texts = [d for d in documents if d.metadata.doc_type == "text"]
    assert any(d.metadata.get("next_chunk_id") for d in texts)
    assert all(d.metadata.get("adjacency_version") == 3 for d in documents)
    attached = [d for d in texts if d.metadata.get("adjacent_table_block_ids_json")]
    assert len(attached) == 2
    assert all(json.loads(d.metadata["adjacent_table_block_ids_json"]) == ["table"] for d in attached)
    isolated = next(d for d in texts if '"isolated"' in d.metadata["block_ids_json"])
    assert "previous_chunk_id" not in isolated.metadata
    assert "next_chunk_id" not in isolated.metadata


@pytest.mark.parametrize("barrier", ["page", "toc", "unreliable"])
def test_table_links_do_not_cross_unreliable_or_navigation_boundaries(tmp_path, barrier):
    document = raw_document()
    first, table, last = document.blocks
    if barrier == "page":
        first = replace(first, info=info("before", page=2))
    elif barrier == "toc":
        table = replace(table, info=info("table", role="toc"))
    else:
        table = replace(table, info=info("table", issues=("reading_order_unavailable",)))
    documents, *_ = ingest(tmp_path, replace(document, blocks=(first, table, last)))
    first_unit = documents[0]
    assert "adjacent_table_block_ids_json" not in first_unit.metadata


@pytest.mark.asyncio
async def test_small_table_full_read_and_direct_table_entry_both_work(tmp_path):
    documents, _, _, reader = ingest(tmp_path)
    for anchor in [documents[0], next(d for d in documents if d.metadata.doc_type == "table")]:
        (table,) = await reader.read(anchor.metadata.chunk_id)
        assert not table.truncated and table.next_row_start is None
        assert table.row_start == 1 and table.row_end == 4
        assert "主体3" in table.content and "323.45" in table.content
        assert table.source_pages == (1,) and table.source_file == "report.pdf"
        assert "完整表格" in table_evidence_item(table)["content"]


@pytest.mark.asyncio
async def test_long_table_paging_preserves_rows_and_reads_all_data(tmp_path):
    documents, _, _, reader = ingest(tmp_path, raw_document(40))
    anchor, cursor, found = documents[0].metadata.chunk_id, 0, []
    while True:
        (table,) = await reader.read(anchor, row_start=cursor, max_chars=512)
        assert len(table.content) <= 512
        assert table.row_end > table.row_start
        found.extend(range(table.row_start, table.row_end))
        if table.next_row_start is None:
            break
        assert table.next_row_start > cursor
        assert "不是全表" in table_evidence_item(table)["content"]
        cursor = table.next_row_start
    assert found == list(range(1, 41))


@pytest.mark.asyncio
async def test_cross_row_subject_is_returned_with_its_values(tmp_path):
    document = raw_document(2)
    table = replace(document.blocks[1], cells=(
        TableCell(0, 1, 0, 1, "主体", column_header=True),
        TableCell(0, 1, 1, 2, "指标", column_header=True),
        TableCell(1, 3, 0, 1, "共同主体"),
        TableCell(1, 2, 1, 2, "100"), TableCell(2, 3, 1, 2, "200"),
    ))
    documents, _, _, reader = ingest(tmp_path, replace(document, blocks=(document.blocks[0], table)))
    (result,) = await reader.read(documents[0].metadata.chunk_id, row_start=2, row_end=3)
    assert (result.row_start, result.row_end) == (1, 3)
    assert all(value in result.content for value in ("共同主体", "100", "200"))


@pytest.mark.asyncio
async def test_oversize_row_is_reported_without_partial_values(tmp_path):
    document = raw_document(1)
    table = replace(document.blocks[1], cells=(
        *document.blocks[1].cells[:2], TableCell(1, 2, 0, 2, "不得截断" * 400),
    ))
    documents, _, _, reader = ingest(tmp_path, replace(document, blocks=(document.blocks[0], table)))
    (result,) = await reader.read(documents[0].metadata.chunk_id, max_chars=512)
    assert "table_row_exceeds_budget" in result.issues
    assert "不得截断" not in result.content
    assert result.truncated and result.row_start == result.row_end


@pytest.mark.asyncio
async def test_cross_source_and_unrelated_table_reads_are_rejected(tmp_path):
    documents, _, evidence, reader = ingest(tmp_path)
    anchor = documents[0].metadata.chunk_id
    with pytest.raises(KnowledgeValidationError):
        await reader.read(anchor, table_block_id="unrelated")
    evidence.save(replace(raw_document(), source_file="foreign.pdf"))
    with pytest.raises(ValueError, match="来源"):
        await reader.read(anchor)
    assert await reader.read("missing") == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"row_start": -1}, {"row_start": 3, "row_end": 2},
                                       {"max_chars": 511}, {"row_start": True}])
async def test_invalid_read_ranges_fail(tmp_path, kwargs):
    documents, _, _, reader = ingest(tmp_path)
    with pytest.raises(KnowledgeValidationError):
        await reader.read(documents[0].metadata.chunk_id, **kwargs)


@pytest.mark.asyncio
async def test_authenticated_http_tool_and_transient_context_form_one_loop(tmp_path):
    documents, chunks, _, reader = ingest(tmp_path, raw_document(160))
    anchor = documents[0].metadata.chunk_id
    services = FakeServices()
    services.rag.get_chunks_by_ids = chunks.get_chunks_by_ids
    services.rag.read_table_evidence = reader.read
    app = create_app(runtime_factory=lambda: services,
                     service_settings=KnowledgeServiceSettings(api_key="test-key"))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            assert (await http.post("/api/v1/table-evidence", json={"anchor_chunk_id": anchor})).status_code == 401
            response = await http.post("/api/v1/table-evidence",
                                      headers={"X-Knowledge-Service-Key": "test-key"},
                                      json={"anchor_chunk_id": anchor, "row_start": 3, "row_end": 2})
            assert response.status_code == 400
        client = HttpRagService(base_url="http://test", api_key="test-key", transport=transport)
        try:
            state = state_with([anchor])
            original = state.messages[-1].content
            deps = replace(dependencies(client.get_chunks_by_ids), table_reader=client.read_table_evidence)
            expanded = await expand_neighbor_context(state, deps)
            payload = json.loads(expanded.messages[-1].content)
            assert not any(i.get("supplement_kind") == "table" for i in payload["data"]["results"])
            assert state.messages[-1].content == original
            tool = create_evidence_tool(
                retrieval_service=client, vision_reader=FigureQuestionReader(FigureReaderConfig()),
            )
            followup = await tool.ainvoke({
                "action": "table", "anchor_chunk_id": anchor, "block_id": "table", "row_start": 0,
            })
            assert followup["ok"]
            next_table = followup["data"]["results"][0]
            assert next_table["content_truncated"] and next_table["next_row_start"] > 0
            cursor = next_table["next_row_start"]
            for _ in range(10):
                if cursor is None:
                    break
                followup = await tool.ainvoke({
                    "action": "table", "anchor_chunk_id": anchor, "block_id": "table", "row_start": cursor,
                })
                assert followup["ok"]
                next_table = followup["data"]["results"][0]
                assert next_table["row_start"] == cursor
                cursor = next_table["next_row_start"]
            assert cursor is None and "主体160" in next_table["content"]
        finally:
            await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [3, 80])
async def test_auto_supplement_only_whole_short_table_and_never_follows_cursor(tmp_path, rows):
    documents, chunks, _, reader = ingest(tmp_path, raw_document(rows))
    anchor = documents[0].metadata.chunk_id
    calls = []

    async def recorded(*args, **kwargs):
        calls.append(kwargs)
        return await reader.read(*args, **kwargs)

    state = state_with([anchor])
    original = state.messages[-1].content
    expanded = await expand_neighbor_context(
        state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=recorded)
    )
    items = json.loads(expanded.messages[-1].content)["data"]["results"]
    assert any(i["chunk_id"] == anchor for i in items)
    assert state.messages[-1].content == original
    assert calls == [{"row_start": 0, "max_chars": 1200}]
    tables = [i for i in items if i.get("supplement_kind") == "table"]
    if rows == 3:
        assert len(tables) == 1
        assert not tables[0]["content_truncated"] and tables[0]["next_row_start"] is None
        assert "完整表格" in tables[0]["content"] and "323.45" in tables[0]["content"]
        assert len(tables[0]["content"]) <= 1200
    else:
        assert not tables
        assert expanded.messages[-1].content == original


@pytest.mark.asyncio
async def test_wide_short_row_table_is_not_auto_included_when_content_is_large(tmp_path):
    document = raw_document(1)
    table = replace(document.blocks[1], cells=(
        *document.blocks[1].cells[:2], TableCell(1, 2, 0, 1, "主体"),
        TableCell(1, 2, 1, 2, "很长的说明" * 400),
    ))
    documents, chunks, _, reader = ingest(tmp_path, replace(document, blocks=(document.blocks[0], table)))
    state = state_with([documents[0].metadata.chunk_id])
    expanded = await expand_neighbor_context(
        state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=reader.read)
    )
    assert expanded.messages[-1].content == state.messages[-1].content


@pytest.mark.asyncio
async def test_direct_table_hit_does_not_auto_expand_its_parent(tmp_path):
    documents, chunks, _, _ = ingest(tmp_path)
    anchor = next(d.metadata.chunk_id for d in documents if d.metadata.doc_type == "table")
    calls = []

    async def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("only adjacent text may trigger automatic short-table supplement")

    state = state_with([anchor])
    expanded = await expand_neighbor_context(
        state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=forbidden)
    )
    assert expanded.messages[-1].content == state.messages[-1].content
    assert not calls


@pytest.mark.asyncio
async def test_short_table_limit_includes_source_wrapper(tmp_path):
    document = raw_document(1)
    table = replace(document.blocks[1], cells=(
        *document.blocks[1].cells[:2], TableCell(1, 2, 0, 1, "主体"),
        TableCell(1, 2, 1, 2, "值" * 1050),
    ))
    documents, chunks, _, reader = ingest(tmp_path, replace(document, blocks=(document.blocks[0], table)))
    anchor = documents[0].metadata.chunk_id
    (full,) = await reader.read(anchor, max_chars=1200)
    assert not full.truncated
    assert len(full.content) <= 1200 < len(table_evidence_item(full)["content"])
    state = state_with([anchor])
    expanded = await expand_neighbor_context(
        state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=reader.read)
    )
    assert expanded.messages[-1].content == state.messages[-1].content


@pytest.mark.asyncio
async def test_each_result_supplements_at_most_two_complete_short_tables(tmp_path):
    template = raw_document(3).blocks[1]
    blocks = []
    for i in range(3):
        blocks.extend((TextBlock(info(f"text{i}"), f"第{i}项财务说明"),
                       replace(template, info=info(f"table{i}"))))
    document = ParsedDocument("doc", "report.pdf", "fake", tuple(blocks), page_count=1)
    documents, chunks, _, reader = ingest(tmp_path, document)
    anchors = [d.metadata.chunk_id for d in documents if d.metadata.doc_type == "text"]
    expanded = await expand_neighbor_context(
        state_with(anchors), replace(dependencies(chunks.get_chunks_by_ids), table_reader=reader.read)
    )
    tables = [i for i in json.loads(expanded.messages[-1].content)["data"]["results"]
              if i.get("supplement_kind") == "table"]
    assert len(tables) == 2
    assert len({i["table_block_id"] for i in tables}) == 2
    assert all(not i["content_truncated"] and i["next_row_start"] is None for i in tables)
    assert sum(len(i["content"]) for i in tables) <= 2400


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [3, 40])
async def test_table_budget_projection_never_cuts_inside_a_row(tmp_path, rows):
    documents, _, _, reader = ingest(tmp_path, raw_document(rows))
    (table,) = await reader.read(documents[0].metadata.chunk_id)
    payload = {"ok": True, "tool": NAME, "query": "财务", "meta": {"result_kind": "knowledge_retrieval"},
               "data": {"results": [table_evidence_item(table)], "has_relevant_content": True}}
    encoded = json.dumps(payload, ensure_ascii=False)
    for projected in [bound_tool_payload(encoded, 1500), project_tool_content(encoded, 1500)]:
        result = json.loads(projected)
        for item in result.get("data", {}).get("results", []):
            if "123.45" in item["content"]:
                assert table.content in item["content"]
            else:
                assert item["content_truncated"]
                assert "未展示" in item["content"]
                assert item["table_block_id"] == "table"
                assert item["next_row_start"] == table.row_start


@pytest.mark.asyncio
async def test_table_failure_keeps_original_hit_and_normal_neighbor(tmp_path):
    document = raw_document()
    document = replace(document, blocks=(
        TextBlock(info("long"), "有意义的连续正文" * 30), *document.blocks,
    ))
    documents, chunks, _, _ = ingest(tmp_path, document)
    anchor = next(d for d in documents if d.metadata.get("adjacent_table_block_ids_json"))

    async def broken(*args, **kwargs):
        raise OSError("evidence unavailable")

    state = state_with([anchor.metadata.chunk_id])
    original = state.messages[-1].content
    expanded = await expand_neighbor_context(
        state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=broken)
    )
    items = json.loads(expanded.messages[-1].content)["data"]["results"]
    assert any(i["chunk_id"] == anchor.metadata.chunk_id for i in items)
    assert any(i.get("role") == "neighbor" for i in items)
    assert not any(i.get("supplement_kind") == "table" for i in items)
    assert state.messages[-1].content == original


@pytest.mark.asyncio
async def test_same_table_is_supplemented_once_across_current_turn(tmp_path):
    documents, chunks, _, reader = ingest(tmp_path)
    anchors = [d.metadata.chunk_id for d in documents if d.metadata.doc_type == "text"]
    first, second = state_with([anchors[0]]), state_with([anchors[-1]])
    state = replace(first, messages=[*first.messages, second.messages[1], second.messages[2]])
    expanded = await expand_neighbor_context(
        state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=reader.read)
    )
    tables = [i for m in expanded.messages if isinstance(m, ToolMessage)
              for i in json.loads(m.content)["data"]["results"] if i.get("supplement_kind") == "table"]
    assert len(tables) == 1


def test_table_continuation_keeps_duplicate_and_total_budgets_without_search_quota():
    name = "read_internal_evidence"

    def call(start, identifier):
        return {"name": name, "id": identifier, "args": {
            "action": "table", "anchor_chunk_id": "anchor", "block_id": "table", "row_start": start,
        }}

    previous = call(0, "previous")
    messages = [HumanMessage(content="读完整表"), AIMessage(content="", tool_calls=[previous]),
                ToolMessage(name=name, tool_call_id="previous", content=json.dumps({
                    "ok": True, "tool": name, "query": "", "data": {}, "meta": {},
                }))]
    values = dict(messages=messages, attempted_rag=3, attempted_search=0, attempted_total=3,
                  config=AgentContext(), retrieval_tool_names=frozenset({NAME}), search_tool_names=frozenset())
    allowed, blocked = _apply_tool_call_budgets([call(0, "repeat"), call(10, "next")], **values)
    assert [c["id"] for c in allowed] == ["next"]
    assert blocked[0][1] == "DUPLICATE_TOOL_QUERY"
    allowed, blocked = _apply_tool_call_budgets([call(10, "hard")], **{**values, "attempted_rag": 6})
    assert len(allowed) == 1 and not blocked
    allowed, blocked = _apply_tool_call_budgets([call(10, "hard")], **{
        **values, "attempted_total": values["config"].total_tool_call_limit,
    })
    assert not allowed and blocked[0][1] == "TOTAL_TOOL_CALL_BUDGET_EXHAUSTED"


@pytest.mark.asyncio
@pytest.mark.parametrize("batches", [1, 2])
async def test_model_sees_table_but_checkpoint_keeps_original_hits(tmp_path, batches):
    documents, chunks, _, reader = ingest(tmp_path)
    anchor = documents[0].metadata.chunk_id

    class Service:
        read_table_evidence = reader.read

        async def search(self, query, **kwargs):
            return RetrievalResult(query, chunks=(RetrievedChunk(
                "行业情况与主要主体的财务数据见下表。", "report.pdf", 1, anchor, doc_type="text",
            ),))

    tool, _ = create_search_tools(retrieval_service=Service(), max_retries=0, timeout=10)

    class Model:
        calls = 0
        saw_table = False

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="", tool_calls=[{"id": "call", "name": NAME,
                                                          "args": {"query": "财务数据"}}])
            self.saw_table = any("323.45" in str(m.get("content") if isinstance(m, dict) else m.content)
                                 for m in messages)
            assert self.saw_table
            return AIMessage(content="已看到表格证据")

    model = Model()
    deps = replace(dependencies(chunks.get_chunks_by_ids, model, (tool,), max_tool_batches=batches),
                   table_reader=reader.read)
    graph = build_base_graph().compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "table-closed-loop"}}
    result = await graph.ainvoke({"messages": [HumanMessage(content="财务数据")]}, context=deps, config=config)
    assert result["messages"][-1].content == "已看到表格证据"
    checkpoint = (await graph.aget_state(config)).values
    raw = next(m for m in checkpoint["messages"] if isinstance(m, ToolMessage))
    assert [i["chunk_id"] for i in json.loads(raw.content)["data"]["results"]] == [anchor]
    assert all(i["chunk_id"] == anchor for i in checkpoint["turn_evidence"])
