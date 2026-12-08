"""在系统临时目录验证Chroma作为唯一Chunk存储；不读取现有知识库。"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from knowledge.contracts import KnowledgeDocument, StoredChunk, normalize_chunk_ids
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.foundation.document_artifacts import document_path
from scripts.bm25_benchmark_baseline import Bm25CandidateRetriever
from knowledge.rag.infrastructure.table_evidence import TableEvidenceReader


class ChromaCorpusProbe:
    """实验读取器：只消费显式注入的隔离集合，不包含迁移或写入。"""

    def __init__(self, collection: Any, page_size: int = 500) -> None:
        self.collection = collection
        self.page_size = page_size
        self.export_pages = 0

    @staticmethod
    def _decode(result: dict) -> list[StoredChunk]:
        return [StoredChunk(chunk_id=identifier, content=text or "", metadata=metadata or {})
                for identifier, text, metadata in zip(
                    result["ids"], result["documents"], result["metadatas"])]

    def list_documents(self) -> list[KnowledgeDocument]:
        expected = self.collection.count()
        documents = []
        seen: set[str] = set()
        self.export_pages = 0
        for offset in range(0, expected, self.page_size):
            result = self.collection.get(
                limit=self.page_size, offset=offset, include=["documents", "metadatas"])
            self.export_pages += 1
            for chunk in self._decode(result):
                if chunk.chunk_id in seen:
                    raise RuntimeError("分页出现重复ID，拒绝将本次结果视为完整语料")
                seen.add(chunk.chunk_id)
                documents.append(KnowledgeDocument(
                    content=chunk.content, metadata=chunk.metadata, document_id=chunk.chunk_id))
        if len(documents) != expected or self.collection.count() != expected:
            raise RuntimeError("分页期间数量变化；本实验要求静止语料，不提供跨页快照")
        return documents

    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> list[StoredChunk]:
        identifiers = normalize_chunk_ids(chunk_ids)
        if not identifiers:
            return []
        result = await asyncio.to_thread(
            self.collection.get, ids=list(identifiers), include=["documents", "metadatas"])
        found = {item.chunk_id: item for item in self._decode(result)}
        return [found[identifier] for identifier in identifiers if identifier in found]

    async def list_chunks(self, *, source_file: str | None = None,
                          offset: int = 0, limit: int | None = None) -> list[StoredChunk]:
        kwargs: dict[str, Any] = {
            "offset": offset, "limit": limit if limit is not None else self.page_size,
            "include": ["documents", "metadatas"],
        }
        if source_file is not None:
            kwargs["where"] = {"$or": [{"source_file": source_file}, {"source": source_file}]}
        result = await asyncio.to_thread(self.collection.get, **kwargs)
        return self._decode(result)


def make_documents(count: int) -> list[KnowledgeDocument]:
    topics = ("新能源汽车销量 电池装机 增长", "风电光伏装机 电力资产 净利润", "半导体先进封装 芯片测试 收入")
    documents = []
    for index in range(count):
        metadata: dict[str, Any] = {
            "chunk_id": f"chunk_{index:08d}", "source_file": f"synthetic/report_{index % 3}.pdf",
            "page": 40, "source_pages": "40", "doc_type": "text", "document_id": "probe_document",
            "block_ids_json": json.dumps([f"text_{index}"]), "adjacency_version": 2,
        }
        if index in (0, 1, 2):
            metadata["source_file"] = "synthetic/report_0.pdf"
        if index == 0:
            metadata.update(doc_type="table", block_ids_json='["table_1"]', entry_role="table_rows")
        elif index == 1:
            metadata.update(adjacent_table_block_ids_json='["table_1"]', next_chunk_id="chunk_00000002")
        elif index == 2:
            metadata["previous_chunk_id"] = "chunk_00000001"
        content = f"证券代码 {index:08d}，{topics[index % 3]}。" + "报告披露季度经营指标与行业供需变化。" * 8
        documents.append(KnowledgeDocument(content=content, metadata=metadata, document_id=f"chunk_{index:08d}"))
    return documents


def write_table_fixture(root: Path) -> None:
    cells = []
    for row, values in enumerate((("企业", "净利润"), ("甲公司", "84.2"), ("乙公司", "63.1"))):
        for column, text in enumerate(values):
            cells.append(dict(row_start=row, row_end=row + 1, column_start=column,
                              column_end=column + 1, text=text, column_header=row == 0))
    document = {
        "document_id": "probe_document", "source_file": "synthetic/report_0.pdf",
        "blocks": [{"kind": "table", "info": {
            "block_id": "table_1", "document_id": "probe_document", "role": "body",
            "quality_state": "usable", "regions": [{"page": 40}], "issues": [],
        }, "row_count": 3, "column_count": 2, "cells": cells}],
    }
    target = document_path(root, "probe_document")
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def timed(call):
    started = time.perf_counter()
    result = call()
    return result, round(time.perf_counter() - started, 6)


def run_shared_body_case(root: Path) -> dict:
    """SQLite唯一正文，Chroma只存向量/ID/过滤元数据，再按命中ID回填。"""
    import chromadb
    from chromadb.config import Settings

    root.mkdir()
    documents = make_documents(20)
    store = SQLiteChunkStoreAdapter(database_path=str(root / "chunks.sqlite3"))
    store.write(documents, batch_label="shared-body", global_offset=0)
    store.finish_ingestion(success=True)
    client = chromadb.PersistentClient(
        path=str(root / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection("vector_only", embedding_function=None)
    vectors = [[float(column == row) for column in range(20)] for row in range(20)]
    collection.upsert(
        ids=[d.document_id for d in documents], embeddings=vectors,
        metadatas=[{"chunk_id": d.document_id, "source_file": d.metadata.source_file}
                   for d in documents],
    )
    raw = collection.get(include=["documents", "metadatas"])
    assert len(raw["ids"]) == 20 and all(text is None for text in raw["documents"])
    hits = collection.query(query_embeddings=[vectors[7]], n_results=3, include=["distances"])
    identifiers = hits["ids"][0]
    assert identifiers[0] == "chunk_00000007"
    hydrated = asyncio.run(store.get_chunks_by_ids(identifiers))
    expected = {d.document_id: d for d in documents}
    assert [d.chunk_id for d in hydrated] == identifiers
    for chunk in hydrated:
        assert chunk.content == expected[chunk.chunk_id].content
        assert chunk.metadata.to_dict() == expected[chunk.chunk_id].metadata.to_dict()
    filtered = collection.query(
        query_embeddings=[vectors[7]], n_results=3, include=["distances"],
        where={"source_file": "synthetic/report_1.pdf"},
    )
    assert all(expected[i].metadata.source_file == "synthetic/report_1.pdf"
               for i in filtered["ids"][0])
    bm25 = Bm25CandidateRetriever.build(store.list_documents(), top_k=3)
    assert bm25.retrieve("证券代码 00000007")[0].document_id == "chunk_00000007"
    write_table_fixture(root / "evidence")
    reader = TableEvidenceReader(corpus=store, root=root / "evidence")
    evidence = asyncio.run(reader.read("chunk_00000001", table_block_id="table_1", max_chars=2000))
    assert len(evidence) == 1 and "84.2" in evidence[0].content
    return {"assertions": "passed", "count": 20, "plaintext_in_chroma": False,
            "checks": ["vector_hit", "id_hydration", "source_filter", "bm25", "parent_table"]}


def run_case(root: Path, count: int) -> dict:
    import chromadb
    from chromadb.config import Settings

    root.mkdir()
    documents = make_documents(count)
    client = chromadb.PersistentClient(
        path=str(root / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection("chunk_probe", embedding_function=None)
    vector = [1.0] + [0.0] * 15

    def write_chroma():
        for start in range(0, count, 1000):
            batch = documents[start:start + 1000]
            collection.upsert(ids=[d.document_id for d in batch], documents=[d.content for d in batch],
                              metadatas=[d.metadata.to_storage_dict() for d in batch],
                              embeddings=[vector] * len(batch))

    _, chroma_write = timed(write_chroma)
    store = SQLiteChunkStoreAdapter(database_path=str(root / "chunks.sqlite3"))
    _, sqlite_write = timed(lambda: store.write(documents, batch_label="probe", global_offset=0))
    store.finish_ingestion(success=True)
    corpus = ChromaCorpusProbe(collection)
    exported, chroma_scan = timed(corpus.list_documents)
    baseline, sqlite_scan = timed(store.list_documents)
    expected = {d.document_id: (d.content, d.metadata.to_dict()) for d in baseline}
    assert {d.document_id: (d.content, d.metadata.to_dict()) for d in exported} == expected
    assert corpus.export_pages == math.ceil(count / corpus.page_size)
    identifiers = [f"chunk_{count - 1:08d}", "chunk_00000000", "missing", "chunk_00000000"]
    rows, id_read = timed(lambda: asyncio.run(corpus.get_chunks_by_ids(identifiers)))
    assert [r.chunk_id for r in rows] == [identifiers[0], identifiers[1]]
    assert asyncio.run(corpus.get_chunks_by_ids([])) == []
    filtered = asyncio.run(corpus.list_chunks(source_file="synthetic/report_1.pdf", limit=11))
    assert filtered and all(row.metadata.source_file == "synthetic/report_1.pdf" for row in filtered)
    page = asyncio.run(corpus.list_chunks(offset=3, limit=7))
    assert len(page) == 7
    neighbors = asyncio.run(corpus.get_chunks_by_ids(["chunk_00000001", "chunk_00000002"]))
    assert neighbors[0].metadata.get("next_chunk_id") == neighbors[1].chunk_id
    assert neighbors[1].metadata.get("previous_chunk_id") == neighbors[0].chunk_id
    write_table_fixture(root / "evidence")
    reader = TableEvidenceReader(corpus=corpus, root=root / "evidence")
    for anchor in ("chunk_00000000", "chunk_00000001"):
        evidence = asyncio.run(reader.read(anchor, table_block_id="table_1", max_chars=2000))
        assert len(evidence) == 1 and not evidence[0].truncated and "84.2" in evidence[0].content
    try:
        asyncio.run(reader.read("chunk_00000001", table_block_id="unrelated_table"))
    except ValueError:
        pass
    else:
        raise AssertionError("跨表引用未拒绝")
    # Canonical ordering avoids treating equal-score tie ordering as a retrieval difference.
    exported.sort(key=lambda d: d.document_id)
    baseline.sort(key=lambda d: d.document_id)
    candidate, bm25_build = timed(lambda: Bm25CandidateRetriever.build(exported, top_k=3))
    reference, baseline_build = timed(lambda: Bm25CandidateRetriever.build(baseline, top_k=3))
    queries = [f"证券代码 {index:08d}" for index in (7, count // 2, count - 1)]
    for query in queries:
        actual = candidate.retrieve(query)
        wanted = reference.retrieve(query)
        assert [d.document_id for d in actual] == [d.document_id for d in wanted]
        tokens = candidate.backend.preprocess_func(query)
        assert list(candidate.backend.vectorizer.get_scores(tokens)) == list(reference.backend.vectorizer.get_scores(tokens))
    target_id = f"chunk_{count - 1:08d}"
    assert candidate.retrieve(queries[-1])[0].document_id == target_id
    reopen_code = """import json,sys,time,chromadb
from chromadb.config import Settings
t=time.perf_counter()
c=chromadb.PersistentClient(path=sys.argv[1],settings=Settings(anonymized_telemetry=False)).get_collection('chunk_probe')
r=c.get(ids=[sys.argv[2]],include=['documents','metadatas'])
assert r['ids']==[sys.argv[2]] and c.count()==int(sys.argv[3])
print(json.dumps({'seconds':time.perf_counter()-t,'count':c.count()}))
"""
    reopened = subprocess.run([sys.executable, "-B", "-c", reopen_code, str(root / "chroma"), target_id, str(count)],
                              check=True, capture_output=True, text=True, timeout=90)
    reopen = json.loads(reopened.stdout.strip().splitlines()[-1])
    return dict(count=count, assertions="passed", export_pages=corpus.export_pages,
                text_characters=sum(len(d.content) for d in documents),
                seconds=dict(chroma_write_without_embedding=chroma_write, sqlite_extra_write=sqlite_write,
                             chroma_paginated_scan=chroma_scan, sqlite_scan=sqlite_scan,
                             chroma_id_read=id_read, bm25_from_chroma=bm25_build,
                             bm25_from_sqlite=baseline_build, new_process_reopen=reopen["seconds"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1000, 10000])
    args = parser.parse_args()
    if any(count < 20 or count > 100000 for count in args.counts):
        parser.error("counts必须在20～100000之间")
    root = Path(tempfile.mkdtemp(prefix="chroma_corpus_probe_"))
    report = {"root": str(root), "note": "合成语料、16维固定向量；无LLM/Embedding服务，非生产磁盘或GPU性能结论；首次BM25计时包含依赖/分词器冷初始化，不用于比较两种来源的算法速度", "cases": []}
    print(json.dumps({"probe_root": str(root)}, ensure_ascii=False), flush=True)
    for index, count in enumerate(args.counts):
        case = run_case(root / f"case_{index}_{count}", count)
        report["cases"].append(case)
        (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(case, ensure_ascii=False), flush=True)
    report["sqlite_only_body"] = run_shared_body_case(root / "shared_body")
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["sqlite_only_body"], ensure_ascii=False), flush=True)
    print("验证完成，报告：" + str(root / "report.json"), flush=True)


if __name__ == "__main__":
    main()
