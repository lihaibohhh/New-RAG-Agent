"""在临时索引中对照图片Embedding输入；保留原始SQLite正文与ID。"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, replace
import json
import logging
import os
from pathlib import Path
import tempfile

import numpy as np

from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.foundation.embedding import EmbeddingProviderAdapter
from knowledge.foundation.retrieval_text import compact_image_text
from knowledge.foundation.vector_index import COLLECTION_NAME
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter
from knowledge.rag.infrastructure.corpus import TitleEvidenceResolver
from knowledge.rag.infrastructure.reranker import RerankerProviderAdapter
from knowledge.rag.infrastructure.vector import ChromaCandidateRetriever
from knowledge.settings import KnowledgeSettings


class ForbiddenCache:
    async def get(self, *args, **kwargs):
        raise AssertionError("query_cache_forbidden")

    async def set(self, *args, **kwargs):
        raise AssertionError("query_cache_forbidden")


class ImageTextReranker:
    def __init__(self, provider: RerankerProviderAdapter) -> None:
        self.provider = provider

    async def rerank(self, query, documents, *, top_n):
        originals = {d.metadata.chunk_id: d for d in documents}
        inputs = [replace(d, content=compact_image_text(d.content)) if d.metadata.doc_type == "image" else d
                  for d in documents]
        ranked, score = await self.provider.rerank(query, inputs, top_n=top_n)
        if any(d.metadata.retrieval_score is None for d in ranked):
            raise RuntimeError("reranker_fallback_detected")
        return [replace(originals[d.metadata.chunk_id], metadata=d.metadata) for d in ranked], score


async def run(base: Path, queries_path: Path, *, compact_reranker: bool = False) -> dict:
    import chromadb
    from chromadb.config import Settings

    base, queries_path = base.resolve(), queries_path.resolve()
    output = Path(tempfile.mkdtemp(prefix="v002-embedding-ablation-"))
    os.chdir(output)
    print(json.dumps({"output": str(output)}), flush=True)
    config = KnowledgeSettings.from_env()
    profile = config.rag.tuning.profile("cuda")
    manifest = json.loads((base / "index-manifest.json").read_text(encoding="utf-8"))
    queries = json.loads(queries_path.read_text(encoding="utf-8"))["queries"]
    targets = set(manifest["target_chunk_ids"])
    corpus = SQLiteChunkStoreAdapter(database_path=str(base / "chunks.sqlite3"))
    original = chromadb.PersistentClient(path=str(base / "chroma"), settings=Settings(anonymized_telemetry=False)).get_collection(COLLECTION_NAME)
    stored = original.get(include=["embeddings", "metadatas"])
    documents = [document for start in range(0, len(stored["ids"]), 100)
                 for document in corpus.get_documents_by_ids(stored["ids"][start:start+100])]
    by_id = {d.metadata.chunk_id: d for d in documents}
    if set(by_id) != set(stored["ids"]):
        raise RuntimeError("index_body_mismatch")
    compact = chromadb.PersistentClient(path=str(output / "chroma"), settings=Settings(anonymized_telemetry=False)).get_or_create_collection(
        COLLECTION_NAME, metadata=original.metadata, embedding_function=None)
    embeddings = EmbeddingProviderAdapter(model_name=config.shared.embedding_model, device="cuda")
    texts = {identifier: compact_image_text(d.content) for identifier, d in by_id.items() if d.metadata.doc_type == "image"}
    changed = [identifier for identifier, text in texts.items() if text != by_id[identifier].content]
    vectors = np.asarray(stored["embeddings"], dtype=np.float32)
    replacements = await asyncio.to_thread(embeddings.get().embed_documents, [texts[i] for i in changed])
    positions = {identifier: n for n, identifier in enumerate(stored["ids"])}
    baseline_vectors = vectors.copy()
    for identifier, value in zip(changed, replacements):
        vectors[positions[identifier]] = value
    compact.upsert(ids=stored["ids"], embeddings=vectors.tolist(), metadatas=stored["metadatas"])
    (output / "target-inputs.json").write_text(json.dumps({i: {"original": by_id[i].content, "compact": texts[i]} for i in targets}, ensure_ascii=False, indent=2), encoding="utf-8")
    provider = RerankerProviderAdapter(device="cuda", inference_concurrency=profile.reranker_concurrency,
        batch_size=profile.reranker_batch_size, model_name=config.rag.reranker.model, threshold=config.rag.reranker.threshold)
    vector = ChromaCandidateRetriever(chroma_dir=str(output / "chroma"), top_k=10, embedding_provider=embeddings.get, store=corpus)
    service = RetrievalApplicationService(cache=ForbiddenCache(), vector_retriever=vector,
        bm25_retriever=SQLiteBm25CandidateRetrieverAdapter(store=corpus, top_k=10),
        reranker=ImageTextReranker(provider) if compact_reranker else provider,
        max_content_chars=config.rag.tuning.max_content_chars, source_top_k=10, rrf_rank_constant=60,
        rerank_candidates=profile.rerank_candidates, rerank_top_n=profile.rerank_top_n,
        reranker_batch_size=profile.reranker_batch_size, device="cuda", title_evidence_resolver=TitleEvidenceResolver(store=corpus))
    rows = []
    try:
        await provider.warmup()
        for case in queries:
            query_vector = np.asarray(await asyncio.to_thread(embeddings.get().embed_query, case["query"]), dtype=np.float32)
            exact = {}
            for name, matrix in (("baseline", baseline_vectors), ("compact", vectors)):
                order = np.argsort(-(matrix @ query_vector))
                exact[name] = [n for n, p in enumerate(order, 1) if stored["ids"][p] in targets]
            result = await service.evaluation_search(case["query"], top_k=5, use_query_cache=False)
            ranks = {stage: [c.rank for c in candidates if c.chunk_id in targets] for stage, candidates in result.stages.items()}
            # 精排若发生fallback会返回None分数，不能把它当真实精排。
            if any(c.score is None for c in result.chunks) or result.degraded_sources:
                raise RuntimeError("retrieval_fallback_detected")
            row = {**case, "exact_vector_ranks": exact, "target_ranks": ranks,
                   "stages": {name: [asdict(c) for c in values] for name, values in result.stages.items()},
                   "timings": result.timings}
            rows.append(row)
            (output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"id": case["id"], "positive": case["expect_target"], "exact": exact,
                              "vector": ranks["vector"], "final": ranks["final"]}), flush=True)
        positive = [r for r in rows if r["expect_target"]]
        negative = [r for r in rows if not r["expect_target"]]
        summary = {"output": str(output), "embedding_changed_image_units": len(changed),
                   "corpus_types": dict(Counter(d.metadata.doc_type for d in documents)),
                   "positive_vector_top10": sum(bool(r["target_ranks"]["vector"]) for r in positive),
                   "positive_final_top5": sum(bool(r["target_ranks"]["final"]) for r in positive),
                   "negative_target_top5": sum(bool(r["target_ranks"]["final"]) for r in negative),
                   "positive_queries": len(positive), "negative_queries": len(negative), "vision_api_calls": 0,
                   "compact_reranker": compact_reranker,
                   "body_unchanged": True, "ids_unchanged": set(compact.get(include=[])["ids"]) == set(stored["ids"])}
        (output / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary
    finally:
        await provider.close()
        await vector.close()
        await embeddings.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--compact-reranker", action="store_true", help="仅精排输入也使用紧凑图文，返回原始正文")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(args.base, args.queries, compact_reranker=args.compact_reranker))


if __name__ == "__main__":
    main()
