from __future__ import annotations

import asyncio
from contextlib import closing
import sqlite3

import pytest

from knowledge.contracts import KnowledgeDocument, KnowledgeNotReadyError
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.foundation.lexical import normalize_lexical_text, tokenize_lexical_text
from knowledge.rag.infrastructure.bm25 import SQLiteBm25CandidateRetrieverAdapter


def document(chunk_id, content):
    return KnowledgeDocument(content=content, document_id=chunk_id, metadata={
        "chunk_id": chunk_id, "source_file": "fixture.pdf", "page": 3,
        "document_id": "parent-document", "block_ids_json": '["block-1"]',
        "next_chunk_id": "next", "adjacent_table_block_ids_json": '["table-1"]',
    })


def ready_store(tmp_path, docs):
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    store.write(docs, batch_label="test", global_offset=0)
    store.finish_ingestion(success=True)
    return store


def test_chinese_search_tokenizer_preserves_finance_and_model_terms():
    tokens = tokenize_lexical_text("ＴＳＭＣ预计2026H1资本开支为520-560亿美元，HBM4带宽3.6TB/s。")
    assert normalize_lexical_text("ＴＳＭＣ HBM4") == "tsmc hbm4"
    assert {"资本开支", "2026h1", "hbm4", "3.6tb/s", "520-560"} <= set(tokens)


def test_fts_returns_chinese_evidence_and_complete_metadata(tmp_path):
    docs = [document("capex", "台积电2026年资本开支指引为520至560亿美元。"),
            document("education", "高等教育毕业生规模继续增长。"),
            document("property", "房地产市场商品房成交面积下降。")]
    store = ready_store(tmp_path, docs)
    retriever = SQLiteBm25CandidateRetrieverAdapter(store=store, top_k=3)
    assert retriever.prepare()
    results = retriever.retrieve("台积电的2026年资本开支是多少？")
    assert results[0].document_id == "capex"
    assert results[0].content == docs[0].content
    assert results[0].metadata.to_dict() == docs[0].metadata.to_dict()
    assert all(d.document_id != "education" for d in results)


def test_fts_preserves_protected_tokens_width_and_query_syntax(tmp_path):
    store = ready_store(tmp_path, [document("a", "HBM4带宽3.6TB/s，资本开支520-560亿美元。"),
                                   document("b", "HBM3带宽2.4TB/s。")])
    for query in ("３．６ＴＢ／ｓ", "520-560", "ＨＢＭ４"):
        assert store.search_lexical(query)[0].document_id == "a"
    assert store.search_lexical("zzznomatch7319") == []
    assert store.search_lexical('" * : ( )') == []
    assert store.search_lexical("") == []


def test_overwrite_removes_old_postings_and_retry_does_not_duplicate(tmp_path):
    store = ready_store(tmp_path, [document("a", "旧技术HBM3方案。")])
    for _ in range(2):
        store.write([document("a", "新技术HBM4方案。")], batch_label="retry", global_offset=0)
        store.finish_ingestion(success=True)
    assert not store.search_lexical("HBM3")
    assert [d.document_id for d in store.search_lexical("HBM4")] == ["a"]
    assert store.readiness()["chunk_count"] == 1


def test_failed_batch_rolls_back_both_body_and_postings(tmp_path, monkeypatch):
    import knowledge.foundation.chunk_store as module
    store = ready_store(tmp_path, [document("a", "HBM3旧内容")])
    encode = module.encode_lexical_text

    def fail_on_old_content(text):
        if text == "HBM3旧内容":
            raise RuntimeError("failure after earlier row was inserted")
        return encode(text)

    monkeypatch.setattr(module, "encode_lexical_text", fail_on_old_content)
    with pytest.raises(RuntimeError):
        store.write([document("b", "rollbackuniquenew881"), document("a", "HBM4新内容")],
                    batch_label="failure", global_offset=0)
    monkeypatch.setattr(module, "encode_lexical_text", encode)
    assert store.readiness()["state"] == "building"
    with pytest.raises(KnowledgeNotReadyError):
        store.search_lexical("HBM3")
    # Inspect the transaction outcome before marking the isolated fixture ready.
    with closing(sqlite3.connect(tmp_path / "chunks.sqlite3")) as c:
        assert c.execute("SELECT chunk_id,content FROM chunks").fetchall() == [("a", "HBM3旧内容")]
    store.finish_ingestion(success=True)
    assert store.search_lexical("HBM3")[0].document_id == "a"
    assert not store.search_lexical("rollbackuniquenew881")


def test_reopen_prepare_and_invalidate_never_scan_or_build(tmp_path, monkeypatch):
    docs = [document("a", "资本开支 HBM4")]
    ready_store(tmp_path, docs)
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))

    def forbidden(*args, **kwargs):
        pytest.fail("read path must not initialize, scan or rebuild")

    monkeypatch.setattr(store, "initialize", forbidden)
    monkeypatch.setattr(store, "list_documents", forbidden)
    retriever = SQLiteBm25CandidateRetrieverAdapter(store=store)
    for _ in range(2):
        assert retriever.prepare()
        assert retriever.retrieve("HBM4")[0].content == docs[0].content
        retriever.invalidate()
    asyncio.run(retriever.close())
    with closing(sqlite3.connect(tmp_path / "chunks.sqlite3")) as c:
        assert c.execute("SELECT terms FROM chunk_terms").fetchall() == [(None,)]


def test_version_change_requires_rebuild_without_mutating_index(tmp_path, monkeypatch):
    import knowledge.foundation.chunk_store as module
    store = ready_store(tmp_path, [document("a", "资本开支")])
    monkeypatch.setattr(module, "lexical_index_version", lambda: "different-tokenizer")
    assert not store.readiness()["ready"]
    with pytest.raises(KnowledgeNotReadyError):
        store.search_lexical("资本开支")
    with pytest.raises(KnowledgeNotReadyError):
        store.write([document("a", "替换")], batch_label="bad", global_offset=0)
    with closing(sqlite3.connect(tmp_path / "chunks.sqlite3")) as c:
        assert c.execute("SELECT content FROM chunks").fetchone()[0] == "资本开支"


def test_common_terms_return_matches_and_empty_corpus_stays_empty(tmp_path):
    store = ready_store(tmp_path, [document(str(i), "资本开支") for i in range(3)])
    assert len(store.search_lexical("资本开支")) == 3
    empty = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "empty.sqlite3"))
    empty.begin_ingestion()
    empty.finish_ingestion(success=True)
    assert not SQLiteBm25CandidateRetrieverAdapter(store=empty).prepare()
    assert empty.search_lexical("资本开支") == []


def test_read_snapshot_keeps_body_and_index_consistent_across_commit(tmp_path):
    store = ready_store(tmp_path, [document("a", "oldunique881")])
    with store._connect() as reader:
        assert reader.execute("SELECT content FROM chunks").fetchone()[0] == "oldunique881"
        store.write([document("a", "newunique772")], batch_label="replace", global_offset=0)
        store.finish_ingestion(success=True)
        assert reader.execute("SELECT content FROM chunks").fetchone()[0] == "oldunique881"
        assert reader.execute("SELECT count(*) FROM chunk_terms WHERE chunk_terms MATCH ?",
                              ('"x' + 'oldunique881'.encode().hex() + '"',)).fetchone()[0] == 1
    assert not store.search_lexical("oldunique881")
    assert store.search_lexical("newunique772")[0].document_id == "a"
