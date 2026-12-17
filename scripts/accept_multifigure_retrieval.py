"""12图固定问题的真实模型回归；只写新临时库，不改版本管理。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.foundation.embedding import EmbeddingProviderAdapter
from knowledge.foundation.retrieval_text import retrieval_text
from knowledge.foundation.vector_index import COLLECTION_NAME
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter
from knowledge.rag.infrastructure.corpus import TitleEvidenceResolver
from knowledge.rag.infrastructure.reranker import RerankerProviderAdapter
from knowledge.rag.infrastructure.vector import ChromaCandidateRetriever
from knowledge.settings import KnowledgeSettings


CASES = [
    ("V001", ["全球GDP在2020至2025年如何变化？", "全球经济总量的年度比较图"]),
    ("V002", ["跨境卖家平均运营平台数量在2023年和2025年分别是多少？", "跨境电商卖家是否越来越倾向于同时经营多个平台？"]),
    ("V007", ["ERP全链路一体化能力由哪些维度决定？", "功能深度平台数量系统数量的三维关系图"]),
    ("D111", ["各GMV区间中国跨境电商卖家数量占比", "中国跨境卖家不同销售规模的数量结构怎样变化？"]),
    ("D112", ["跨境电商卖家生存现状的四种类型", "蓬勃型挣扎型整合型困境型卖家占比"]),
    ("D150", ["新加坡云计算市场中各公司的份额", "亚马逊微软谷歌阿里巴巴在新加坡云市场的格局"]),
    ("D157", ["北美西欧占海外电商市场的份额", "海外电商规模主要集中在哪些地区？"]),
    ("storage", ["全球存储芯片市场规模与半导体市场占比图", "存储行业在全球芯片产业中的规模占比变化"]),
    ("pc", ["2029年AI PC渗透率及PC出货量", "人工智能电脑的市场普及趋势图"]),
    ("server", ["全球服务器出货量及AI渗透率", "AI服务器市场的出货增长趋势"]),
    ("investment", ["中国电源与电网投资金额变化", "风电太阳能投资在电源投资中的占比"]),
    ("power", ["中国用电量及发电量情况图", "各类电源发电量和占比的年度变化"]),
]


class NoCache:
    async def get(self, *args, **kwargs):
        raise AssertionError("query_cache_forbidden")

    async def set(self, *args, **kwargs):
        raise AssertionError("query_cache_forbidden")


async def run(base: Path, fresh: Path, vision: Path, deferred: Path) -> dict:
    import chromadb
    from chromadb.config import Settings

    base, fresh, vision, deferred = [p.resolve() for p in (base, fresh, vision, deferred)]
    output = Path(tempfile.mkdtemp(prefix="multifigure-retrieval-"))
    os.chdir(output)
    print(json.dumps({"output": str(output)}), flush=True)
    config = KnowledgeSettings.from_env()
    profile = config.rag.tuning.profile("cuda")
    old_store = SQLiteChunkStoreAdapter(database_path=str(base / "chunks.sqlite3"))
    fresh_store = SQLiteChunkStoreAdapter(database_path=str(fresh / "chunks.sqlite3"))
    old_docs, fresh_docs = old_store.list_documents(), fresh_store.list_documents()
    documents = old_docs + fresh_docs
    lookup = {i["id"]: i for p in (vision, deferred) for i in json.loads(p.read_text())["items"]}
    targets = {name: {d.metadata.chunk_id for d in documents
                     if lookup[name]["block_id"] in json.loads(d.metadata.get("block_ids_json", "[]"))}
               for name, _ in CASES[:7]}
    tokens = {"storage": "全球存储芯片市场规模", "pc": "PC 出货量", "server": "全球服务器出货量",
              "investment": "近年中国电源及电网投资情况", "power": "中国用电量及发电量情况图"}
    for name, token in tokens.items():
        targets[name] = {d.metadata.chunk_id for d in fresh_docs if d.metadata.doc_type == "image" and token in d.content}
    if any(not ids for ids in targets.values()):
        raise RuntimeError("target_missing")
    corpus = SQLiteChunkStoreAdapter(database_path=str(output / "chunks.sqlite3"))
    corpus.write(documents, batch_label="multifigure", global_offset=0)
    corpus.finish_ingestion(success=True)
    original = chromadb.PersistentClient(path=str(base / "chroma"), settings=Settings(anonymized_telemetry=False)).get_collection(COLLECTION_NAME)
    stored = original.get(include=["embeddings"])
    mapping = dict(zip(stored["ids"], stored["embeddings"]))
    embeddings = EmbeddingProviderAdapter(model_name=config.shared.embedding_model, device="cuda")
    fresh_vectors = await asyncio.to_thread(embeddings.get().embed_documents, [d.content for d in fresh_docs])
    mapping.update({d.metadata.chunk_id: v for d, v in zip(fresh_docs, fresh_vectors)})
    raw_vectors = np.asarray([mapping[d.metadata.chunk_id] for d in documents], dtype=np.float32).tolist()
    inputs = [retrieval_text(d) for d in documents]
    changes = [i for i, d in enumerate(documents) if inputs[i] != d.content]
    new_vectors = np.asarray(raw_vectors, dtype=np.float32).copy()
    values = await asyncio.to_thread(embeddings.get().embed_documents, [inputs[i] for i in changes])
    for i, value in zip(changes, values):
        new_vectors[i] = value
    provider = RerankerProviderAdapter(device="cuda", inference_concurrency=1, batch_size=profile.reranker_batch_size,
        model_name=config.rag.reranker.model, threshold=config.rag.reranker.threshold)
    report = {"output": str(output), "figures": 12, "queries": 24, "chunks": len(documents), "modes": {}}
    try:
        await provider.warmup()
        for mode, vectors in (("baseline", raw_vectors), ("production_compact", new_vectors.tolist())):
            directory = output / mode
            collection = chromadb.PersistentClient(path=str(directory), settings=Settings(anonymized_telemetry=False)).get_or_create_collection(COLLECTION_NAME, metadata=original.metadata, embedding_function=None)
            collection.upsert(ids=[d.metadata.chunk_id for d in documents], embeddings=vectors,
                              metadatas=[{"chunk_id": d.metadata.chunk_id} for d in documents])
            vector = ChromaCandidateRetriever(chroma_dir=str(directory), top_k=10, embedding_provider=embeddings.get, store=corpus)
            service = RetrievalApplicationService(cache=NoCache(), vector_retriever=vector,
                bm25_retriever=SQLiteBm25CandidateRetrieverAdapter(store=corpus), reranker=provider,
                source_top_k=10, rrf_rank_constant=60, rerank_candidates=profile.rerank_candidates,
                rerank_top_n=profile.rerank_top_n, title_evidence_resolver=TitleEvidenceResolver(store=corpus))
            rows = []
            guard = patch("knowledge.rag.infrastructure.reranker.retrieval_text", lambda d: d.content) if mode == "baseline" else nullcontext()
            with guard:
                for name, queries in CASES:
                    for query in queries:
                        result = await service.evaluation_search(query, top_k=5)
                        if result.degraded_sources or any(c.score is None for c in result.chunks):
                            raise RuntimeError("real_model_fallback")
                        ranks = {s: [c.rank for c in candidates if c.chunk_id in targets[name]] for s, candidates in result.stages.items()}
                        rows.append({"target": name, "query": query, "ranks": ranks,
                                     "final": [asdict(c) for c in result.stages["final"]]})
                        print(json.dumps({"mode": mode, "target": name, "final": ranks["final"]}), flush=True)
            (output / f"{mode}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            report["modes"][mode] = {"vector_top10": sum(bool(r["ranks"]["vector"]) for r in rows),
                "final_top5": sum(bool(r["ranks"]["final"]) for r in rows),
                "per_image": {name: sum(bool(r["ranks"]["final"]) for r in rows if r["target"] == name) for name, _ in CASES}}
            await vector.close()
        report["external_api_calls"] = 0
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return report
    finally:
        await provider.close()
        await embeddings.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "fresh", "vision", "deferred"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.base, args.fresh, args.vision, args.deferred))
