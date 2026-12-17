"""向量库无正文，SQLite 回填及跨存储失败恢复；全部使用临时库与假向量。"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from functools import partial

import pytest

from knowledge.contracts import KnowledgeDocument, KnowledgeNotReadyError
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.foundation.vector_index import COLLECTION_NAME
from knowledge.ingestion.infrastructure.storage import ChromaVectorWriterAdapter, CompositeVectorIndexWriter
from knowledge.rag.infrastructure.vector import ChromaCandidateRetriever
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.contracts import CacheLookupResult


@pytest.fixture(autouse=True)
def isolated_metrics(tmp_path, monkeypatch):
    import knowledge.ingestion.infrastructure.storage as storage

    monkeypatch.setattr(storage, "timer", partial(storage.timer, log_path=tmp_path / "metrics.jsonl"))


class Embeddings:
    def embed_documents(self, texts):
        return [{"甲": [1., 0.], "乙": [0., 1.], "丙": [-1., 0.]}[text[0]] for text in texts]

    def embed_query(self, query):
        return [1., 0.]


def fixture(tmp_path):
    docs = [KnowledgeDocument(content=f"{name}公司的完整证据 HBM4", document_id=f"chunk-{name}", metadata={
        "chunk_id": f"chunk-{name}", "document_id": "parent", "source_file": "fixture.pdf",
        "page": 3, "doc_type": "text", "industry": "半导体", "block_ids_json": '["text-1"]',
        "adjacent_table_block_ids_json": '["table-1"]', "next_chunk_id": "next",
    }) for name in ("丙", "甲", "乙")]
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    writer = ChromaVectorWriterAdapter(chroma_dir=str(tmp_path / "chroma"), embedding_provider=Embeddings)
    composite = CompositeVectorIndexWriter(writer, store)
    composite.begin_ingestion(source_root=str(tmp_path))
    composite.write(docs, batch_label="fixture", global_offset=0)
    composite.finish_ingestion(success=True)
    retriever = ChromaCandidateRetriever(chroma_dir=str(tmp_path / "chroma"), top_k=10,
                                         embedding_provider=Embeddings, store=store)
    return docs, store, writer, composite, retriever


def test_chroma_stores_no_body_and_vector_hits_hydrate_in_rank_order(tmp_path):
    docs, store, writer, _, retriever = fixture(tmp_path)
    raw = writer._collection.get(include=["documents", "metadatas"])
    assert raw["documents"] == [None] * 3
    assert all("block_ids_json" not in m and "next_chunk_id" not in m for m in raw["metadatas"])
    assert all(m["source_file"] == "fixture.pdf" for m in raw["metadatas"])
    result = retriever.retrieve("测试")
    assert [d.document_id for d in result] == ["chunk-甲", "chunk-乙", "chunk-丙"]
    expected = {d.document_id: d for d in docs}
    for d in result:
        assert d.content == expected[d.document_id].content
        assert d.metadata.to_dict() == expected[d.document_id].metadata.to_dict()
    assert store.search_lexical("HBM4")
    asyncio.run(retriever.close())
    assert retriever._collection is None


def test_image_writer_compacts_embedding_without_changing_sqlite_evidence(tmp_path):
    raw = "[图题 p1 原生引用] 平台数量\n[来源 p1 原生引用] 来源\n[同页章节 p1 版面关联，待核验] 章节\n2023\n~2\n2025\n~4"
    doc = KnowledgeDocument(content=raw, metadata={"chunk_id": "image", "doc_type": "image", "source_file": "report.pdf"})
    class ImageEmbedding:
        def embed_documents(self, texts):
            assert texts == ["平台数量\n2023\n~2\n2025\n~4"]
            return [[1., 0.]]
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    writer = CompositeVectorIndexWriter(ChromaVectorWriterAdapter(chroma_dir=str(tmp_path / "chroma"), embedding_provider=ImageEmbedding), store)
    writer.write([doc], batch_label="image", global_offset=0)
    writer.finish_ingestion(success=True)
    assert store.get_documents_by_ids(["image"])[0].content == raw


def test_missing_sqlite_evidence_is_reported_instead_of_returning_empty_body(tmp_path):
    _, store, _, _, retriever = fixture(tmp_path)
    with store._connect(write=True) as connection:
        connection.execute("DELETE FROM chunks WHERE chunk_id='chunk-甲'")
    with pytest.raises(KnowledgeNotReadyError, match="不一致"):
        retriever.retrieve("测试")


def test_second_store_failure_blocks_reads_and_retry_is_idempotent(tmp_path, monkeypatch):
    docs, store, writer, composite, retriever = fixture(tmp_path)
    write = store.write

    def failing(*args, **kwargs):
        raise OSError("sqlite failure after vector commit")

    composite.begin_ingestion(source_root=str(tmp_path))
    monkeypatch.setattr(store, "write", failing)
    with pytest.raises(OSError):
        composite.write(docs, batch_label="fail", global_offset=0)
    composite.finish_ingestion(success=False)
    with pytest.raises(KnowledgeNotReadyError, match="incomplete"):
        retriever.retrieve("query")
    monkeypatch.setattr(store, "write", write)
    composite.begin_ingestion(source_root=str(tmp_path))
    composite.write(docs, batch_label="retry", global_offset=0)
    composite.finish_ingestion(success=True)
    assert writer._collection.count() == 3
    assert store.readiness()["chunk_count"] == 3
    assert len(retriever.retrieve("query")) == 3


def test_new_process_resources_reopen_vector_only_collection(tmp_path):
    _, _, _, _, retriever = fixture(tmp_path)
    asyncio.run(retriever.close())
    reopened_store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    reopened = ChromaCandidateRetriever(chroma_dir=str(tmp_path / "chroma"), top_k=1,
                                        embedding_provider=Embeddings, store=reopened_store)
    assert reopened.retrieve("query")[0].document_id == "chunk-甲"
    assert reopened._get_collection().name == COLLECTION_NAME
    code = '''
import json,sys
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.rag.infrastructure.vector import ChromaCandidateRetriever
class Embeddings:
    def embed_query(self, query): return [1.,0.]
store=SQLiteChunkStoreAdapter(database_path=sys.argv[1])
r=ChromaCandidateRetriever(chroma_dir=sys.argv[2],top_k=1,embedding_provider=Embeddings,store=store)
hits=r.retrieve("query")
print(json.dumps([d.document_id for d in hits]))
'''
    child = subprocess.run([sys.executable, "-B", "-c", code,
                            str(tmp_path / "chunks.sqlite3"), str(tmp_path / "chroma")],
                           capture_output=True, text=True, check=True, timeout=30,
                           encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert json.loads(child.stdout) == ["chunk-甲"]


@pytest.mark.asyncio
async def test_hybrid_fusion_rerank_preserve_evidence_from_both_real_indexes(tmp_path):
    docs, store, _, _, vector = fixture(tmp_path)

    class Cache:
        async def get(self, query):
            return CacheLookupResult()

        async def set(self, *args, **kwargs):
            pass

    class Reranker:
        async def rerank(self, query, documents, *, top_n):
            return documents[:top_n], 1.

    service = RetrievalApplicationService(
        cache=Cache(), vector_retriever=vector,
        bm25_retriever=SQLiteBm25CandidateRetrieverAdapter(store=store), reranker=Reranker(),
    )
    trace = await service._retrieve_with_trace("HBM4", filters=None, mode="hybrid")
    assert len(trace.bm25_candidates) == len(trace.vector_candidates) == 3
    assert not trace.degraded_sources
    result = await service.search("HBM4", top_k=3, use_query_cache=False)
    assert {chunk.chunk_id for chunk in result.chunks} == {doc.document_id for doc in docs}
    assert all(chunk.source_file == "fixture.pdf" and chunk.source_page == 3 for chunk in result.chunks)
    assert all("完整证据" in chunk.content for chunk in result.chunks)
