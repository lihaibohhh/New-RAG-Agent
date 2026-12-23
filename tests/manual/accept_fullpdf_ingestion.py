"""三份完整PDF的隔离建库验收，按需调用视觉模型并记录实际用量。"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import threading
import time

import httpx

from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.foundation.embedding import EmbeddingProviderAdapter
from knowledge.foundation.pdf_images import PdfCropRef
from knowledge.foundation.vector_index import COLLECTION_NAME
from knowledge.ingestion.document_processing import JsonDocumentStore
from knowledge.ingestion.document_processing.figure_policy import figure_decisions
from knowledge.ingestion.infrastructure.parsing.figure_vision import FigureVisionEnricher
from knowledge.ingestion.runtime import LocalIngestionService
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter
from knowledge.rag.infrastructure.corpus import TitleEvidenceResolver
from knowledge.rag.infrastructure.reranker import RerankerProviderAdapter
from knowledge.rag.infrastructure.vector import ChromaCandidateRetriever
from knowledge.settings import KnowledgeSettings


def size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size


class NoCache:
    async def get(self, *args, **kwargs):
        raise AssertionError("query_cache_forbidden")

    async def set(self, *args, **kwargs):
        raise AssertionError("query_cache_forbidden")


async def run(root: Path) -> None:
    root = root.resolve()
    output = root / "build"
    output.mkdir(exist_ok=False)
    os.chdir(output)
    config = KnowledgeSettings.from_env()
    key = config.ingestion.figure_vision.api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    calls = []

    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.url.host != "api.deepseek.com" or not key:
                raise RuntimeError("vision_destination_or_credentials_unavailable")
            if len(calls) >= 12:
                raise RuntimeError("acceptance_vision_budget_exhausted")
            record = {"status": "attempted"}
            calls.append(record)
            try:
                async with httpx.AsyncHTTPTransport(retries=0) as inner:
                    response = await inner.handle_async_request(request)
                    await response.aread()
                record["status"] = response.status_code
                if response.is_success:
                    record["usage"] = response.json().get("usage", {})
                return response
            finally:
                (output / "calls.json").write_text(json.dumps(calls, ensure_ascii=False, indent=2))

    transport = Transport()
    vision_config = config.ingestion.figure_vision.model_copy(update={"enabled": True, "api_key": key,
        "max_figures_per_document": 2, "thinking_mode": "disabled", "schema_retries": 1})
    ingestion = config.ingestion.model_copy(update={"image_storage": "deferred", "evidence_store_path": str(output / "evidence"),
        "hash_record_path": str(output / "hashes.json"), "figure_vision": vision_config,
        "batch": config.ingestion.batch.model_copy(update={"workers": 1, "batch_size": 128}),
        "docling": config.ingestion.docling.model_copy(update={"enabled": True, "strict_mode": True,
            "parser_mode": "docling", "max_pages_per_task": 3, "task_timeout": 900.0})})
    embeddings = EmbeddingProviderAdapter(model_name=config.shared.embedding_model, device="cuda")
    corpus = SQLiteChunkStoreAdapter(database_path=str(output / "chunks.sqlite3"))
    class Changed:
        count = 0
        async def notify_index_changed(self):
            self.count += 1
    changed = Changed()
    service = LocalIngestionService(ingestion, chroma_dir=str(output / "chroma"), embedding_provider=embeddings.get,
        chunk_store_provider=lambda: corpus, knowledge_write_lock=threading.RLock(),
        index_changed_provider=lambda: changed, source_root=str(root / "inputs"))
    service._document_parser._figure_enricher = FigureVisionEnricher(vision_config, transport=transport).enrich
    started = time.monotonic()
    try:
        report = await service.ingest(str(root / "inputs"))
        first_calls = len(calls)
        repeat = await service.ingest(str(root / "inputs"))
        if repeat.status != "up_to_date" or len(calls) != first_calls:
            raise RuntimeError("repeat_build_not_idempotent")
        import chromadb
        collection = chromadb.PersistentClient(path=str(output / "chroma")).get_collection(COLLECTION_NAME, embedding_function=None)
        docs = corpus.list_documents()
        if set(collection.get(include=[])["ids"]) != {d.metadata.chunk_id for d in docs}:
            raise RuntimeError("index_ids_mismatch")
        store = JsonDocumentStore(output / "evidence", source_root=root / "inputs", defer_images=True)
        summaries = []
        for path in (store.root / "documents").glob("*.json"):
            doc = store.load(json.loads(path.read_text())["document_id"])
            audit = store.load_quality_audit(doc.document_id)
            summaries.append({"source": doc.source_file, "pages": doc.page_count, "quality": audit.get("status"),
                "decisions": [asdict(d) for d in figure_decisions(doc)], "vision": audit.get("figure_vision_selection", {}),
                "vision_failures": [w for w in doc.warnings if w.startswith("figure_vision:failed:")]})
        profile = config.rag.tuning.profile("cuda")
        reranker = RerankerProviderAdapter(device="cuda", inference_concurrency=1, batch_size=profile.reranker_batch_size,
            model_name=config.rag.reranker.model, threshold=config.rag.reranker.threshold)
        vector = ChromaCandidateRetriever(chroma_dir=str(output / "chroma"), top_k=10, embedding_provider=embeddings.get, store=corpus)
        rag = RetrievalApplicationService(cache=NoCache(), vector_retriever=vector, bm25_retriever=SQLiteBm25CandidateRetrieverAdapter(store=corpus),
            reranker=reranker, rerank_candidates=profile.rerank_candidates, title_evidence_resolver=TitleEvidenceResolver(store=corpus))
        queries = {"中国跨境电商物流行业": "跨境电商物流", "高端消费复苏": "高端消费复苏",
                   "全球存储芯片市场规模": "全球存储芯片", "AI PC出货量及渗透率": "全球存储芯片"}
        results = []
        try:
            await reranker.warmup()
            for query, expected_source in queries.items():
                result = await rag.evaluation_search(query, top_k=5)
                if result.degraded_sources or any(c.score is None for c in result.chunks):
                    raise RuntimeError("retrieval_degraded")
                final = [asdict(c) for c in result.stages["final"]]
                if not final or expected_source not in final[0]["source_file"]:
                    raise RuntimeError("retrieval_expected_source_missing")
                results.append({"query": query, "final": final})
        finally:
            await reranker.close()
            await vector.close()
        crops = []
        for path in (store.root / "documents").glob("*.json"):
            doc = store.load(json.loads(path.read_text())["document_id"])
            actions = {d.block_id: d.action for d in figure_decisions(doc)}
            figure = next((b for b in doc.blocks if isinstance(getattr(b, "asset", None), PdfCropRef)
                           and actions.get(b.info.block_id) == "original_text"), None)
            if figure is not None:
                png = await asyncio.to_thread(store.load_asset, figure.asset)
                if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise RuntimeError("invalid_crop")
                crops.append({"source": doc.source_file, "page": figure.asset.page, "bytes": len(png)})
        result = {"ingestion": asdict(report), "repeat": asdict(repeat), "seconds": round(time.monotonic()-started, 2),
            "chunks": len(docs), "vector_count": collection.count(), "calls": calls, "documents": summaries,
            "queries": results, "crops": crops, "index_changed_events": changed.count,
            "storage_bytes": {"source_pdfs": size(root / "inputs"), "evidence": size(store.root),
                              "chroma": size(output / "chroma"),
                              "sqlite": sum(p.stat().st_size for p in output.glob("chunks.sqlite3*"))},
            "pngs_in_evidence": len(list(store.root.rglob("*.png")))}
        (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"report": str(output / "report.json"), "status": report.status, "chunks": len(docs),
                          "calls": len(calls), "repeat": repeat.status, "seconds": result["seconds"],
                          "storage_bytes": result["storage_bytes"]}, ensure_ascii=False), flush=True)
    finally:
        await service.close()
        await embeddings.close()
        await transport.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.resolve().is_relative_to(Path("/tmp")):
        parser.error("验收根目录必须位于系统临时目录")
    asyncio.run(run(args.root))
