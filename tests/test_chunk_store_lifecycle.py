"""正式建库状态、只读查询及中断恢复；所有数据库均在临时目录。"""
from __future__ import annotations

import asyncio
from contextlib import closing
import sqlite3
from types import SimpleNamespace

import pytest

from knowledge.contracts import KnowledgeDocument, KnowledgeNotReadyError
from knowledge.foundation.chunk_store import SQLiteChunkStoreAdapter
from knowledge.ingestion.infrastructure.storage import CompositeVectorIndexWriter, JsonIngestionManifestAdapter
from knowledge.ingestion.service import IngestionPipeline
from knowledge.rag.infrastructure.corpus import ChunkCorpusAdapter


def documents():
    return [KnowledgeDocument(f"body {i}", metadata={"chunk_id": f"id-{i}"}) for i in range(3)]


def run_build(tmp_path, monkeypatch, *, fail_batch=None, manifest_failure=False):
    import knowledge.ingestion.service as service
    from knowledge.settings import IngestionBatchSettings

    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    source = tmp_path / "report.txt"
    source.write_text("input", encoding="utf-8")
    monkeypatch.setattr(service, "_parse_one", lambda args: (
        args[0], args[1], documents(), None, .01, None,
    ))
    phases = []

    def vector_write(items, **kwargs):
        assert store.readiness()["state"] == "building"
        with pytest.raises(KnowledgeNotReadyError):
            asyncio.run(ChunkCorpusAdapter(store=store).list_chunks(limit=1))
        phases.append(len(items))
        if len(phases) == fail_batch:
            raise OSError("synthetic vector failure")

    manifest = JsonIngestionManifestAdapter(tmp_path / "manifest.json")
    if manifest_failure:
        monkeypatch.setattr(manifest, "save", lambda record: (_ for _ in ()).throw(OSError("manifest failure")))
    pipeline = IngestionPipeline(
        writer=CompositeVectorIndexWriter(SimpleNamespace(write=vector_write), store),
        manifest=manifest, preflight=object(), document_parser=object(), index_changed=object(),
        config=IngestionBatchSettings(workers=1, batch_size=2),
    )
    kwargs = dict(data_path=tmp_path, data_dir=str(tmp_path), all_files=[source],
                  new_files=[(source, "fingerprint")], skipped_files=[], hash_record={})
    return store, manifest, pipeline, kwargs, phases


def test_full_build_marks_ready_only_after_all_batches(tmp_path, monkeypatch):
    store, manifest, pipeline, kwargs, phases = run_build(tmp_path, monkeypatch)
    result = pipeline._run_pipeline(**kwargs)
    assert phases == [2, 1]
    assert result["status"] == "completed"
    assert manifest.load()[str(kwargs["all_files"][0])] == "fingerprint"
    assert store.readiness() == {"ready": True, "state": "ready", "chunk_count": 3}
    assert len(asyncio.run(ChunkCorpusAdapter(store=store).list_chunks(limit=1))) == 1


@pytest.mark.parametrize("failure", ["vector", "manifest"])
def test_failed_build_preserves_rows_but_stays_unavailable(tmp_path, monkeypatch, failure):
    store, manifest, pipeline, kwargs, phases = run_build(
        tmp_path, monkeypatch, fail_batch=2 if failure == "vector" else None,
        manifest_failure=failure == "manifest",
    )
    with pytest.raises(OSError):
        pipeline._run_pipeline(**kwargs)
    assert store.readiness() == {"ready": False, "state": "incomplete"}
    with closing(sqlite3.connect(tmp_path / "chunks.sqlite3")) as connection:
        assert connection.execute("SELECT count(*) FROM chunks").fetchone()[0] > 0
    with pytest.raises(KnowledgeNotReadyError):
        asyncio.run(ChunkCorpusAdapter(store=store).get_chunks_by_ids(["id-0"]))
    if failure == "vector":
        assert manifest.load() == {}
        # 使用新实例模拟服务重启；不自动迁移，重跑后按ID更新。
        restarted = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
        assert restarted.readiness()["state"] == "incomplete"
        restarted.write(documents(), batch_label="retry", global_offset=0)
        restarted.finish_ingestion(success=True)
        assert restarted.readiness()["chunk_count"] == 3


def test_reads_never_create_or_initialize_missing_database(tmp_path):
    path = tmp_path / "missing" / "chunks.sqlite3"
    store = SQLiteChunkStoreAdapter(database_path=str(path))
    assert store.readiness()["state"] == "uninitialized"
    with pytest.raises(KnowledgeNotReadyError):
        asyncio.run(store.list_chunks(limit=1))
    assert not path.parent.exists()


def test_unmarked_database_is_not_adopted_or_replaced(tmp_path):
    path = tmp_path / "chunks.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE untouched(value TEXT)")
        connection.execute("INSERT INTO untouched VALUES ('preserve')")
        connection.commit()
    store = SQLiteChunkStoreAdapter(database_path=str(path))
    corpus = ChunkCorpusAdapter(store=store)
    with pytest.raises(KnowledgeNotReadyError):
        corpus.list_documents()
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT value FROM untouched").fetchone()[0] == "preserve"
        assert connection.execute("SELECT name FROM sqlite_master WHERE name='chunks'").fetchone() is None


def test_connection_is_closed_and_read_path_has_no_ddl(tmp_path):
    store = SQLiteChunkStoreAdapter(database_path=str(tmp_path / "chunks.sqlite3"))
    store.write(documents(), batch_label="test", global_offset=0)
    store.finish_ingestion(success=True)
    with store._connect() as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("CREATE TABLE forbidden(value TEXT)")
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
    assert len(asyncio.run(store.list_chunks())) == 3


def test_retry_finishes_state_after_last_manifest_was_saved(tmp_path, monkeypatch):
    from knowledge.ingestion.service import _file_hash

    store, manifest, pipeline, kwargs, _ = run_build(tmp_path, monkeypatch)
    source = kwargs["all_files"][0]
    kwargs["new_files"] = [(source, _file_hash(source))]
    finish = store.finish_ingestion
    fail_once = True

    def interrupted_finish(*, success):
        nonlocal fail_once
        if success and fail_once:
            fail_once = False
            raise OSError("interrupted before ready")
        finish(success=success)

    monkeypatch.setattr(store, "finish_ingestion", interrupted_finish)
    with pytest.raises(OSError, match="before ready"):
        pipeline._run_pipeline(**kwargs)
    assert manifest.load()[str(source)] == _file_hash(source)
    assert store.readiness()["state"] == "incomplete"
    assert not store.complete_pending_ingestion(source_root=str(tmp_path / "other"))
    with pytest.raises(KnowledgeNotReadyError, match="上次"):
        store.begin_ingestion(source_root=str(tmp_path / "other"))
    notifications = []

    async def notify():
        notifications.append(True)

    pipeline._index_changed = SimpleNamespace(notify_index_changed=notify)
    report = pipeline.ingest_sync(str(tmp_path))
    assert report.status == "completed" and report.chunks_written == 0
    assert report.cache_invalidated and report.details["state_recovered"]
    assert notifications == [True]
    assert store.readiness()["ready"]


def test_non_strict_partial_build_cannot_become_ready(tmp_path, monkeypatch):
    import knowledge.ingestion.service as service
    from knowledge.settings import IngestionBatchSettings

    store, manifest, pipeline, kwargs, _ = run_build(tmp_path, monkeypatch)
    bad = tmp_path / "bad.txt"
    bad.write_text("bad", encoding="utf-8")
    kwargs["all_files"].append(bad)
    kwargs["new_files"].append((bad, "bad-hash"))
    monkeypatch.setattr(service, "_parse_one", lambda args: (
        args[0], args[1], [] if args[0] == str(bad) else documents(),
        "parse failure" if args[0] == str(bad) else None, .01, None,
    ))
    pipeline._config = IngestionBatchSettings(workers=1, batch_size=2, fail_fast=False)
    result = pipeline._run_pipeline(**kwargs)
    assert result["status"] == "partial" and result["files_failed"] == 1
    assert str(bad) not in manifest.load()
    assert store.readiness()["state"] == "incomplete"
