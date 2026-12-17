"""隔离验收V002真实Embedding、混合召回和精排；不调用外部生成模型。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import tempfile
import time

from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter, STORAGE_SCHEMA
from knowledge.foundation.embedding import EmbeddingProviderAdapter
from knowledge.foundation.lexical import lexical_index_version
from knowledge.foundation.vector_index import VECTOR_FORMAT, VECTOR_FORMAT_KEY
from knowledge.ingestion.document_processing import DocumentProcessor, JsonDocumentStore, to_parse_result
from knowledge.ingestion.document_processing.figure_policy import POLICY_VERSION
from knowledge.ingestion.infrastructure.parsing.figure_context import enrich_figure_context
from knowledge.ingestion.infrastructure.parsing.tokenization import TokenizerTokenCounter
from knowledge.ingestion.infrastructure.storage import ChromaVectorWriterAdapter
from knowledge.ingestion.parsing import parse_result_to_documents
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter
from knowledge.rag.infrastructure.corpus import TitleEvidenceResolver
from knowledge.rag.infrastructure.page_evidence import PageEvidenceReader
from knowledge.rag.infrastructure.reranker import RerankerProviderAdapter
from knowledge.rag.infrastructure.vector import ChromaCandidateRetriever
from knowledge.settings import KnowledgeSettings


class ForbiddenCache:
    async def get(self, *args, **kwargs):
        raise AssertionError("acceptance_query_cache_forbidden")

    async def set(self, *args, **kwargs):
        raise AssertionError("acceptance_query_cache_forbidden")

    async def clear(self):
        pass


class StrictReranker:
    def __init__(self, provider: RerankerProviderAdapter) -> None:
        self.provider = provider

    async def rerank(self, query, documents, *, top_n):
        result, score = await self.provider.rerank(query, documents, top_n=top_n)
        if any(d.metadata.retrieval_score is None for d in result):
            raise RuntimeError("reranker_fallback_detected")
        return result, score

    async def warmup(self):
        await self.provider.warmup()


def block_ids(metadata) -> list[str]:
    return json.loads(metadata.get("block_ids_json", "[]"))


async def run(evidence: Path, target_manifest: Path, queries_path: Path, device: str) -> dict:
    evidence, target_manifest, queries_path = evidence.resolve(), target_manifest.resolve(), queries_path.resolve()
    output = Path(tempfile.mkdtemp(prefix="v002-real-retrieval-"))
    # 生产计时器默认使用相对日志路径；专用验收进程将其限定在临时目录。
    os.chdir(output)
    print(json.dumps({"output": str(output)}, ensure_ascii=False), flush=True)
    settings = KnowledgeSettings.from_env()
    profile = settings.rag.tuning.profile(device)
    counter = TokenizerTokenCounter(settings.ingestion.docling.chunking_tokenizer,
                                    settings.ingestion.docling.chunking_max_tokens)
    processor = DocumentProcessor(count_tokens=counter, max_tokens=settings.ingestion.docling.chunking_max_tokens)
    target = next(i for i in json.loads(target_manifest.read_text(encoding="utf-8"))["items"] if i["id"] == "V002")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))["queries"]
    reader = JsonDocumentStore(evidence)
    documents, corpus_info = [], []
    projection = JsonDocumentStore(output / "evidence", defer_images=True)
    for path in sorted((evidence / "documents").glob("*.json")):
        original = reader.load(json.loads(path.read_text(encoding="utf-8"))["document_id"])
        store = JsonDocumentStore(evidence, source_root=original.source_pdf.root_path, defer_images=True)
        document = await enrich_figure_context(original, store)
        processed = await asyncio.to_thread(processor.process, document)
        chunks = parse_result_to_documents(to_parse_result(processed), original_path=document.source_file)
        documents.extend(chunks)
        projection.save(processed.document)
        corpus_info.append({"source": document.source_file, "pages": document.page_count,
                            "chunks": len(chunks), "source_sha256": document.source_pdf.sha256})
        print(json.dumps({"prepared": corpus_info[-1]}, ensure_ascii=False), flush=True)
    targets = {d.metadata.chunk_id for d in documents if target["block_id"] in block_ids(d.metadata)}
    if not targets:
        raise RuntimeError("target_not_in_corpus")
    corpus = SQLiteChunkStoreAdapter(database_path=str(output / "chunks.sqlite3"))
    corpus.write(documents, batch_label="v002-acceptance", global_offset=0)
    corpus.finish_ingestion(success=True)
    embeddings = EmbeddingProviderAdapter(model_name=settings.shared.embedding_model, device=device)
    writer = ChromaVectorWriterAdapter(chroma_dir=str(output / "chroma"), embedding_provider=embeddings.get)
    embedding_started = time.monotonic()
    await asyncio.to_thread(writer.write, documents, batch_label="v002-acceptance", global_offset=0)
    embedding_seconds = round(time.monotonic()-embedding_started, 2)
    collection = writer._collection
    stored_ids = set(collection.get(include=[])["ids"])
    if stored_ids != {d.metadata.chunk_id for d in documents}:
        raise RuntimeError("chroma_sqlite_id_mismatch")
    dimension = len(collection.get(ids=[next(iter(targets))], include=["embeddings"])["embeddings"][0])
    manifest = {"embedding_model": settings.shared.embedding_model, "normalized_embeddings": True,
                "dimension": dimension, "reranker_model": settings.rag.reranker.model,
                "threshold": settings.rag.reranker.threshold, "profile": profile.model_dump(),
                "policy_version": POLICY_VERSION, "vector_format": collection.metadata.get(VECTOR_FORMAT_KEY),
                "expected_vector_format": VECTOR_FORMAT, "chunk_store_schema": STORAGE_SCHEMA,
                "lexical_index_version": lexical_index_version(), "tokenizer": counter.model_name,
                "chunk_max_tokens": counter.max_tokens, "documents": corpus_info,
                "chunks": len(documents), "target_chunk_ids": sorted(targets),
                "corpus_sha256": hashlib.sha256(json.dumps(
                    [(d.metadata.chunk_id, d.content) for d in documents], ensure_ascii=False).encode()).hexdigest(),
                "packages": {p: version(p) for p in ("chromadb", "sentence-transformers", "transformers")},
                "embedding_seconds": embedding_seconds}
    (output / "index-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"indexed": len(documents), "dimension": dimension, "seconds": embedding_seconds}), flush=True)
    vector = ChromaCandidateRetriever(chroma_dir=str(output / "chroma"), top_k=10,
                                      embedding_provider=embeddings.get, store=corpus)
    bm25 = SQLiteBm25CandidateRetrieverAdapter(store=corpus, top_k=10)
    provider = RerankerProviderAdapter(device=device, inference_concurrency=profile.reranker_concurrency,
                                       batch_size=profile.reranker_batch_size, model_name=settings.rag.reranker.model,
                                       threshold=settings.rag.reranker.threshold)
    reranker = StrictReranker(provider)
    service = RetrievalApplicationService(cache=ForbiddenCache(), vector_retriever=vector, bm25_retriever=bm25,
        reranker=reranker, max_content_chars=settings.rag.tuning.max_content_chars, source_top_k=10,
        rrf_rank_constant=60, rerank_candidates=profile.rerank_candidates, rerank_top_n=profile.rerank_top_n,
        reranker_batch_size=profile.reranker_batch_size, device=device,
        title_evidence_resolver=TitleEvidenceResolver(store=corpus))
    pages = PageEvidenceReader(corpus=corpus, root=projection.root)
    rows = []
    try:
        await reranker.warmup()
        for case in queries:
            result = await service.evaluation_search(case["query"], top_k=5, use_query_cache=False)
            stages = {name: [asdict(c) for c in candidates] for name, candidates in result.stages.items()}
            ranks = {name: [c["rank"] for c in candidates if c["chunk_id"] in targets]
                     for name, candidates in stages.items()}
            same_page = [c["rank"] for c in stages["final"]
                         if c["source_file"] == target["source_file"] and c["source_page"] == target["pdf_page"]]
            reachable = False
            for candidate in stages["final"]:
                if candidate["rank"] not in same_page:
                    continue
                catalogue = await pages.list(candidate["chunk_id"])
                if any(c.block_id == target["block_id"] for c in catalogue):
                    reachable = True
                    break
            row = {**case, "target_ranks": ranks, "same_page_ranks": same_page,
                   "target_reachable_from_final_page": reachable, "stages": stages,
                   "timings": result.timings, "degraded_sources": list(result.degraded_sources)}
            if result.degraded_sources:
                raise RuntimeError("retrieval_degraded")
            rows.append(row)
            (output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"id": case["id"], "positive": case["expect_target"],
                              "target_ranks": ranks, "same_page_ranks": same_page, "reachable": reachable},
                             ensure_ascii=False), flush=True)
        positives = [r for r in rows if r["expect_target"]]
        negatives = [r for r in rows if not r["expect_target"]]
        summary = {"output": str(output), "queries": len(rows), "positive_queries": len(positives),
                   "positive_vector_top10": sum(bool(r["target_ranks"]["vector"]) for r in positives),
                   "positive_reranker_input": sum(bool(r["target_ranks"]["reranker_input"]) for r in positives),
                   "positive_final_top5": sum(bool(r["target_ranks"]["final"]) for r in positives),
                   "positive_page_reachable": sum(r["target_reachable_from_final_page"] for r in positives),
                   "negative_target_top5": sum(bool(r["target_ranks"]["final"]) for r in negatives),
                   "vision_api_calls": 0, "index": manifest}
        (output / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary
    finally:
        await pages.close()
        await vector.close()
        await provider.close()
        await embeddings.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("tests/fixtures/v002_retrieval_queries.json"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(args.evidence, args.target_manifest, args.queries, args.device))


if __name__ == "__main__":
    main()
