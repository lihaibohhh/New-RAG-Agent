"""邻接关系的来源边界、轮次额度、预算优先级及结构质量闭环。"""

import json
from dataclasses import replace

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from knowledge.contracts import TableEvidence

from react_agent.agent.config import AgentContext
from react_agent.agent.context_management.neighbors import expand_neighbor_context
from react_agent.agent.context_management.projection import project_tool_content
from tests.test_chunk_lookup_and_neighbors import dependencies, payload, state_with, stored
from tests.test_multipage_and_cross_rag import message
from tests.test_table_evidence_loop import ingest, raw_document


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"document_id": "foreign"}, {"section_id": "another-section"},
    {"source_file": "foreign.pdf"}, {"page": 99}, {"page": 1},
    {"quality_state": "excluded"}, {"quality_state": "uncertain"},
    {"adjacency_version": 2}, {"section_id": ""}, {"role": "heading"},
    {"previous_chunk_id": "another-anchor"},
])
async def test_wrong_or_stale_neighbors_cannot_enter_model_input(changes):
    neighbor = stored("N", previous_chunk_id="A")
    neighbor = replace(neighbor, metadata={**dict(neighbor.metadata), **changes})
    corpus = {"A": stored("A", next_chunk_id="N"), "N": neighbor}

    async def reader(ids):
        return [corpus[i] for i in ids if i in corpus]

    state = state_with(["A"])
    result = await expand_neighbor_context(state, dependencies(reader))
    assert result.messages == state.messages


@pytest.mark.asyncio
async def test_switch_disables_reads_but_preserves_turn_dedup(monkeypatch):
    monkeypatch.setenv("ENABLE_NEIGHBOR_CONTEXT", "false")
    assert AgentContext().enable_neighbor_context is False

    async def forbidden(ids):
        pytest.fail("关闭邻接后不应查库")

    state = state_with(["A"])
    assert (await expand_neighbor_context(state, dependencies(forbidden))).messages == state.messages


@pytest.mark.asyncio
async def test_multiple_rag_calls_share_six_text_neighbors_and_never_expand_two_hops():
    corpus = {}
    anchors = []
    for i in range(8):
        key = f"A{i}"
        anchors.append(key)
        corpus[key] = stored(key, next_chunk_id=f"N{i}")
        corpus[f"N{i}"] = stored(f"N{i}", previous_chunk_id=key, next_chunk_id=f"second{i}")
        corpus[f"second{i}"] = stored(f"second{i}", previous_chunk_id=f"N{i}")
    calls = []

    async def reader(ids):
        calls.extend(ids)
        return [corpus[i] for i in ids if i in corpus]

    state = replace(state_with([]), messages=[HumanMessage(content="q"),
                    message(anchors[:4], "one", "q1"), message(anchors[4:], "two", "q2")])
    expanded = await expand_neighbor_context(state, dependencies(reader))
    items = [i for m in expanded.messages if isinstance(m, ToolMessage)
             for i in json.loads(m.content)["data"]["results"]]
    assert sum(i.get("role") == "neighbor" for i in items) == 6
    assert sum(i.get("role") != "neighbor" for i in items) == 8
    assert not any(i.startswith("second") for i in calls)


@pytest.mark.asyncio
async def test_large_neighbor_is_skipped_without_consuming_whole_turn_allowance():
    corpus = {"A": stored("A", previous_chunk_id="P", next_chunk_id="N"),
              "P": replace(stored("P", next_chunk_id="A"), content="超长" * 9000),
              "N": stored("N", previous_chunk_id="A")}

    async def reader(ids):
        return [corpus[i] for i in ids]

    expanded = await expand_neighbor_context(state_with(["A"]), dependencies(reader))
    assert [i["chunk_id"] for i in json.loads(expanded.messages[-1].content)["data"]["results"]] == ["A", "N"]


@pytest.mark.asyncio
async def test_character_allowance_is_shared_across_tool_messages():
    corpus = {}
    for i, size in enumerate((9000, 9000, 100)):
        corpus[f"A{i}"] = stored(f"A{i}", next_chunk_id=f"N{i}")
        corpus[f"N{i}"] = replace(stored(f"N{i}", previous_chunk_id=f"A{i}"), content="文" * size)

    async def reader(ids):
        return [corpus[i] for i in ids]

    state = replace(state_with([]), messages=[HumanMessage(content="q"),
                    *(message([f"A{i}"], f"call{i}", f"q{i}") for i in range(3))])
    expanded = await expand_neighbor_context(state, dependencies(reader))
    neighbors = [i for m in expanded.messages if isinstance(m, ToolMessage)
                 for i in json.loads(m.content)["data"]["results"] if i.get("role") == "neighbor"]
    assert [i["chunk_id"] for i in neighbors] == ["N0", "N2"]
    assert sum(len(i["content"]) for i in neighbors) <= 16000


@pytest.mark.asyncio
async def test_multiple_rag_calls_share_two_whole_tables():
    corpus = {f"A{i}": stored(f"A{i}", adjacent_table_block_ids_json=json.dumps([f"T{i}"])) for i in range(3)}
    reads = []

    async def reader(ids):
        return [corpus[i] for i in ids]

    async def tables(identifier, **kwargs):
        reads.append(identifier)
        i = identifier[1:]
        return (TableEvidence(
            evidence_id=f"table_evidence_{i}", anchor_chunk_id=identifier,
            document_id="report", table_block_id=f"T{i}", source_file="report.pdf",
            source_pages=(2,), content=f"表头：指标/值\n产能/10{i}", row_start=1,
            row_end=2, total_rows=2, truncated=False,
        ),)

    state = replace(state_with([]), messages=[HumanMessage(content="q"),
                    *(message([f"A{i}"], f"call{i}", f"q{i}") for i in range(3))])
    expanded = await expand_neighbor_context(state, replace(dependencies(reader), table_reader=tables))
    results = [i for m in expanded.messages if isinstance(m, ToolMessage)
               for i in json.loads(m.content)["data"]["results"]]
    assert sum(i.get("supplement_kind") == "table" for i in results) == 2
    assert reads == ["A0", "A1"]
    assert all(any(i["chunk_id"] == f"A{n}" for i in results) for n in range(3))


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"document_id": "other"}, {"source_pages": (99,)}, {"table_block_id": "unrelated"},
    {"truncated": True}, {"issues": ("table_headers_unknown",)}, {"anchor_chunk_id": "unrelated-anchor"},
])
async def test_invalid_table_response_cannot_bypass_attachment_boundaries(changes):
    async def reader(ids):
        return [stored(i, adjacent_table_block_ids_json='["T"]') for i in ids]

    async def tables(identifier, **kwargs):
        evidence = TableEvidence(
            evidence_id="table_evidence_T", anchor_chunk_id=identifier,
            document_id="report", table_block_id="T", source_file="report.pdf",
            source_pages=(2,), content="表头：指标/值\n产能/100", row_start=1,
            row_end=2, total_rows=2, truncated=False,
        )
        return (replace(evidence, **changes),)

    state = state_with(["A"])
    expanded = await expand_neighbor_context(state, replace(dependencies(reader), table_reader=tables))
    assert expanded.messages == state.messages


@pytest.mark.parametrize("budget", [512, 700, 1024, 2048])
def test_budget_preserves_actual_hit_before_previous_neighbor(budget):
    original = payload(["A"])
    original["data"]["results"][0].update(role="anchor", content="核心命中事实")
    original["data"]["results"].insert(0, {
        "chunk_id": "P", "source": "report.pdf", "page": 1,
        "content": "补充上文" * 100, "role": "neighbor", "position": "previous",
        "anchor_chunk_id": "A",
    })
    projected = json.loads(project_tool_content(json.dumps(original, ensure_ascii=False), budget))
    items = projected["data"]["results"]
    anchor = next(i for i in items if i["chunk_id"] == "A")
    assert "核心命中事实" in anchor["content"]
    assert len(json.dumps(projected, ensure_ascii=False, separators=(",", ":"))) <= budget
    if any(i["chunk_id"] == "P" for i in items):
        assert [i["chunk_id"] for i in items] == ["P", "A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reasons,blocked", [
    (("table_context_layout",), False),
    (("table_context_layout", "table_native_text_difference", "table_preview_unavailable"), False),
    (("table_context_layout", "table_column_alignment"), True),
    (("table_native_text_difference",), True),
    ((), True),
])
async def test_table_structure_decision_matches_ingestion_and_auto_context(tmp_path, reasons, blocked):
    document = raw_document()
    table = document.blocks[1]
    table = replace(table, info=replace(table.info, quality_state="uncertain", quality_reasons=reasons))
    assert table.structure_uncertain is blocked
    document = replace(document, blocks=(document.blocks[0], table, document.blocks[2]))
    documents, chunks, _, reader = ingest(tmp_path, document)
    anchor = documents[0].metadata.chunk_id
    direct = next(d.metadata.chunk_id for d in documents if d.metadata.doc_type == "table")
    (evidence,) = await reader.read(direct)
    assert ("table_relations_unconfirmed" in evidence.issues) is blocked
    assert bool(documents[0].metadata.get("adjacent_table_block_ids_json")) is (not blocked)
    state = state_with([anchor])
    expanded = await expand_neighbor_context(state, replace(dependencies(chunks.get_chunks_by_ids), table_reader=reader.read))
    tables = [i for i in json.loads(expanded.messages[-1].content)["data"]["results"]
              if i.get("supplement_kind") == "table"]
    assert bool(tables) is (not blocked)
    if tables:
        assert "323.45" in tables[0]["content"]
        assert "完整表格" in tables[0]["content"]
