"""固定六题的真实Agent图表读取验收，重放已保存检索，不访问正式知识库。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile

from knowledge.contracts import KnowledgeDocument, RetrievalResult, RetrievedChunk
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter


CASES = ("q04", "q07", "q15", "q17", "q18", "q20")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def prepare(source):
    root = Path(tempfile.mkdtemp(prefix="pdf_evidence_loop_"))
    manifest = read(source / "manifest.json")
    samples = {
        s["source_file"]: s for s in manifest["samples"] if not s.get("synthetic_scan")
    }
    save(root / "manifest.json", manifest)
    # 文档保留摘页包真实页码，原报告页码通过冻结manifest解释，避免改写原证据。
    for sample in samples.values():
        shutil.copytree(
            source / "runs" / "vision" / sample["id"] / "evidence",
            root / "evidence",
            dirs_exist_ok=True,
        )
    original = SQLiteChunkStoreAdapter(
        database_path=str(source / "runs/retrieval_enhanced/enhanced/chunks.sqlite3")
    )
    mapped = []
    for document in original.list_documents():
        meta = document.metadata.to_dict()
        sample = samples[meta["source_file"]]
        reverse = {p: i + 1 for i, p in enumerate(sample["pages"])}
        meta.update(
            source_file=sample["id"] + ".pdf",
            source_path="",
            source_page=reverse.get(document.metadata.source_page),
            source_pages=[reverse[p] for p in document.metadata.source_pages],
        )
        mapped.append(KnowledgeDocument(document.content, meta, document.document_id))
    chunks = SQLiteChunkStoreAdapter(database_path=str(root / "chunks.sqlite3"))
    chunks.write(mapped, batch_label="isolated-evidence-loop", global_offset=0)
    chunks.finish_ingestion(success=True)
    fixtures = Path(__file__).parents[2] / "tests/fixtures"
    questions = {
        q["id"]: q for q in read(fixtures / "pdf_stability_questions.json")["cases"]
    }
    retrieval = {
        r["id"]: r for r in read(source / "runs/retrieval_enhanced/retrieval.json")
    }
    selected = []
    for identifier in CASES:
        row = retrieval[identifier]
        evidence = []
        for item in row["evidence"]:
            sample = samples[item["source_file"]]
            reverse = {p: i + 1 for i, p in enumerate(sample["pages"])}
            evidence.append(
                {
                    "content": item["content"],
                    "chunk_id": item["chunk_id"],
                    "source_file": sample["id"] + ".pdf",
                    "source_page": reverse.get(item["source_page"]),
                    "source_pages": [reverse[p] for p in item["source_pages"]],
                    "doc_type": item.get("doc_type"),
                }
            )
        selected.append(
            {
                "id": identifier,
                "query": questions[identifier]["query"],
                "evidence": evidence,
            }
        )
    save(root / "cases.json", selected)
    save(
        root / "scope.json",
        {
            "scope": "real Agent graph + HTTP codec + evidence readers; frozen retrieval replay",
            "cases": CASES,
            "max_api_calls": 36,
            "max_output_tokens_per_call": 1200,
            "source_page_convention": "actual excerpt-pack pages; original report mapping in manifest.json",
        },
    )
    print(root, flush=True)


async def run(root, label="agent_run", selected=None, max_api_calls=36):
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2"):
        os.environ[name] = "false"
    import httpx
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import MemorySaver
    from types import SimpleNamespace

    from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
    from agent_tools.config import FigureReaderConfig
    from agent_tools.rag import create_search_tools
    from knowledge.client import HttpRagService
    from knowledge.server import create_app
    from knowledge.settings import KnowledgeServiceSettings
    from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
    from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader
    from react_agent.agent.config import AgentContext
    from react_agent.agent.contracts.dependencies import (
        AgentDependencies,
        ToolCapability,
    )
    from react_agent.agent.service import AgentService
    from react_agent.agent.workflow.graph import build_base_graph

    output = root / label
    output.mkdir(exist_ok=False)
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise ValueError("缺少指定环境凭据")
    chunks = SQLiteChunkStoreAdapter(database_path=str(root / "chunks.sqlite3"))
    pages = PageEvidenceReader(corpus=chunks, root=root / "evidence")
    tables = TableEvidenceReader(corpus=chunks, root=root / "evidence")
    count = 0

    class CountedTransport(httpx.AsyncBaseTransport):
        def __init__(self):
            self.inner = httpx.AsyncHTTPTransport(retries=0)

        async def handle_async_request(self, request):
            nonlocal count
            if count >= max_api_calls:
                raise RuntimeError("fixed_api_budget_exhausted")
            count += 1
            number = count
            body = json.loads(request.content)
            response = await self.inner.handle_async_request(request)
            await response.aread()
            record = {
                "call": number,
                "model": body.get("model"),
                "status": response.status_code,
                "contains_image": any(
                    isinstance(m.get("content"), list) for m in body.get("messages", [])
                ),
            }
            if response.is_success:
                record["response"] = response.json()
            save(output / "calls" / f"{number:03d}.json", record)
            return response

        async def aclose(self):
            await self.inner.aclose()

    class FrozenService:
        case = None
        get_chunks_by_ids = chunks.get_chunks_by_ids
        read_table_evidence = tables.read
        list_page_evidence = pages.list
        read_figure_evidence = pages.figure

        async def search(self, query, **kwargs):
            return RetrievalResult(
                query=query,
                chunks=tuple(RetrievedChunk(**item) for item in self.case["evidence"]),
                stage="frozen_real_retrieval_replay",
            )

        async def close(self):
            pass

    frozen = FrozenService()
    settings = KnowledgeServiceSettings(
        api_key="isolated-test-key", warmup_on_start=False
    )
    app = create_app(
        runtime_factory=lambda: SimpleNamespace(
            rag=frozen, ingestion=None, close=frozen.close
        ),
        service_settings=settings,
    )
    reports = []
    async with app.router.lifespan_context(app):
        service = HttpRagService(
            base_url="http://isolated-knowledge",
            api_key="isolated-test-key",
            transport=httpx.ASGITransport(app=app),
        )
        try:
            for case in read(root / "cases.json"):
                if selected and case["id"] not in selected:
                    continue
                frozen.case = case
                start = count
                async with httpx.AsyncClient(
                    transport=CountedTransport(), timeout=90
                ) as model_client:
                    model = ChatOpenAI(
                        model="deepseek-flash",
                        base_url="https://api.deepseek.com",
                        api_key=key,
                        timeout=90,
                        max_retries=0,
                        http_async_client=model_client,
                        extra_body={
                            "thinking": {"type": "disabled"},
                            "max_tokens": 900,
                        },
                    )
                    vision = FigureQuestionReader(
                        FigureReaderConfig(enabled=True, api_key=key),
                        transport=CountedTransport(),
                    )
                    tools = (
                        *create_search_tools(
                            retrieval_service=service, max_retries=0, timeout=60
                        ),
                        create_evidence_tool(
                            retrieval_service=service, vision_reader=vision
                        ),
                    )
                    config = AgentContext(
                        enable_web_search=False,
                        max_model_rounds=6,
                        max_tool_batches=5,
                        max_tool_retries=1,
                    )
                    dependencies = AgentDependencies(
                        config=config,
                        model_provider=lambda: model,
                        tools=tools,
                        tool_capabilities={
                            t.name: frozenset({ToolCapability.EVIDENCE_READING})
                            if t.name == "read_internal_evidence" else frozenset({ToolCapability.KNOWLEDGE_RETRIEVAL})
                            for t in tools
                        },
                        model_ref="deepseek/deepseek-flash",
                        model_context_window_tokens=32768,
                        reserved_completion_tokens=900,
                        chunk_reader=service.get_chunks_by_ids,
                        table_reader=service.read_table_evidence,
                    )
                    graph = build_base_graph().compile(checkpointer=MemorySaver())
                    agent = AgentService(dependencies, graph)
                    try:
                        result = await agent.invoke(
                            [HumanMessage(content=case["query"])],
                            thread_id="validation:" + case["id"],
                        )
                        messages = [
                            m.model_dump(mode="json") for m in result["messages"]
                        ]
                        text = json.dumps(messages, ensure_ascii=False)
                        if "data:image/" in text or '"image_base64"' in text:
                            raise ValueError("image_leaked_into_checkpoint")
                        record = {
                            "id": case["id"],
                            "query": case["query"],
                            "answer": result["messages"][-1].content,
                            "messages": messages,
                            "tool_runs": result.get("tool_runs", []),
                            "termination_reason": result.get("termination_reason"),
                            "api_calls": count - start,
                            "raw_image_in_state": False,
                        }
                    except Exception as exc:
                        record = {
                            "id": case["id"],
                            "error_type": type(exc).__name__,
                            "api_calls": count - start,
                        }
                    reports.append(record)
                    save(output / "results.json", reports)
                    print(
                        json.dumps(
                            {
                                k: v
                                for k, v in record.items()
                                if k
                                in {
                                    "id",
                                    "error_type",
                                    "api_calls",
                                    "termination_reason",
                                }
                            }
                        ),
                        flush=True,
                    )
        finally:
            await service.close()
    save(
        output / "summary.json",
        {
            "cases": len(reports),
            "api_calls": count,
            "failed": sum("error_type" in r for r in reports),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "probe"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", default="agent_run")
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--max-api-calls", type=int, choices=range(1, 37), default=36)
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "probe":
        asyncio.run(probe(args.root, args.skip_vision))
    else:
        asyncio.run(run(args.root, args.label, args.cases, args.max_api_calls))


async def probe(root, skip_vision=False):
    """在真实原始结构上验证目标行，另对缺单位负例只调用一次视觉模型。"""
    from agent_tools.evidence import FigureQuestionReader, create_evidence_tool
    from agent_tools.config import FigureReaderConfig
    from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
    from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader
    from types import SimpleNamespace

    target = root / ("table_probe_v3.json" if skip_vision else "reading_probe_v2.json")
    if target.exists():
        raise ValueError("不覆盖已有probe或重复收费调用")
    cases = {r["id"]: r for r in read(root / "cases.json")}
    chunks = SQLiteChunkStoreAdapter(database_path=str(root / "chunks.sqlite3"))
    pages = PageEvidenceReader(corpus=chunks, root=root / "evidence")
    tables = TableEvidenceReader(corpus=chunks, root=root / "evidence")
    results = {"tables": [], "negative_vision": None}
    for identifier, query in (("q04", "成交面积同比"), ("q07", "2024")):
        seen = set()
        for hit in cases[identifier]["evidence"]:
            for item in await pages.list(hit["chunk_id"]):
                if item.kind != "table" or item.block_id in seen:
                    continue
                seen.add(item.block_id)
                evidence = await tables.read(
                    hit["chunk_id"],
                    table_block_id=item.block_id,
                    page_scope=True,
                    row_query=query,
                )
                for row in evidence:
                    from dataclasses import asdict

                    results["tables"].append({"id": identifier, **asdict(row)})
    save(target, results)
    if skip_vision:
        print(
            json.dumps({"table_views": len(results["tables"]), "api_calls": 0}),
            flush=True,
        )
        return
    case = cases["q18"]
    chosen = None
    for hit in case["evidence"]:
        for item in await pages.list(hit["chunk_id"]):
            if item.kind == "figure" and "全球镁锭产量占比" in item.title:
                chosen = (hit["chunk_id"], item.block_id)
                break
        if chosen:
            break
    if not chosen:
        raise ValueError("负例图未找到，不发送API")
    service = SimpleNamespace(
        list_page_evidence=pages.list,
        read_table_evidence=tables.read,
        read_figure_evidence=pages.figure,
    )
    tool = create_evidence_tool(
        retrieval_service=service,
        vision_reader=FigureQuestionReader(
            FigureReaderConfig(
                enabled=True, api_key=os.environ.get("DEEPSEEK_API_KEY", "")
            )
        ),
    )
    results["negative_vision"] = await tool.ainvoke(
        {
            "anchor_chunk_id": chosen[0],
            "action": "figure",
            "block_id": chosen[1],
            "query": case["query"],
        }
    )
    save(target, results)
    print(
        json.dumps(
            {
                "table_views": len(results["tables"]),
                "negative_ok": results["negative_vision"]["ok"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
