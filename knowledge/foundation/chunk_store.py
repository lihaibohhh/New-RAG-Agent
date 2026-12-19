"""供建库写入与检索读取共享的规范化 Chunk Store。"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from collections.abc import Iterator
import json
import sqlite3
import time
from pathlib import Path

from knowledge.contracts import (
    ChunkMetadata, DocumentScope, KnowledgeDocument, KnowledgeNotReadyError, StoredChunk, normalize_chunk_ids,
)
from knowledge.foundation.lexical import (
    encode_lexical_text, lexical_index_version, lexical_match_expression,
)

STORAGE_SCHEMA = "chunks-fts5-v1"


class SQLiteChunkStoreAdapter:
    """唯一正文及同事务更新的持久化关键词索引，不保存 embedding。"""

    def __init__(self, *, database_path: str) -> None:
        self._path = Path(database_path).expanduser().resolve()

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        if write:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self._path, timeout=30)
        else:
            if not self._path.is_file():
                raise KnowledgeNotReadyError("Chunk库不存在，请先完成建库")
            connection = sqlite3.connect(self._path.as_uri() + "?mode=ro", uri=True, timeout=2)
        try:
            if write:
                connection.execute("PRAGMA synchronous=FULL")
            else:
                connection.execute("PRAGMA query_only=ON")
                connection.execute("BEGIN")
            yield connection
            if write:
                connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect(write=True) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    document_id TEXT,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunk_store_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                    ON chunks(document_id);
                """
            )
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name='chunk_terms' AND type='table'"
            ).fetchone()
            if not exists:
                if connection.execute("SELECT 1 FROM chunks LIMIT 1").fetchone():
                    raise KnowledgeNotReadyError("知识库索引结构不完整，请重新建库")
                connection.execute(
                    "CREATE VIRTUAL TABLE chunk_terms USING fts5(terms, content='')"
                )
                connection.execute(
                    "INSERT INTO chunk_store_state(key,value) VALUES('lexical_version',?)",
                    (lexical_index_version(),),
                )
            self._require_lexical_schema(connection)

    @staticmethod
    def _row(document: KnowledgeDocument, fallback_id: str) -> tuple[object, ...]:
        chunk_id = document.metadata.chunk_id or document.document_id or fallback_id
        metadata = document.metadata.to_dict()
        metadata.setdefault("chunk_id", chunk_id)
        return (
            chunk_id,
            document.content,
            json.dumps(
                metadata,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
            document.document_id,
            time.time(),
        )

    def write(
        self,
        documents: list[KnowledgeDocument],
        *,
        batch_label: str,
        global_offset: int,
    ) -> None:
        del batch_label
        if not documents:
            return
        self.begin_ingestion()
        rows = [
            self._row(document, f"chunk_{global_offset + index}")
            for index, document in enumerate(documents)
        ]
        terms = [encode_lexical_text(document.content) for document in documents]
        with self._connect(write=True) as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_lexical_schema(connection)
            for row, encoded in zip(rows, terms):
                existing = connection.execute(
                    "SELECT rowid,content FROM chunks WHERE chunk_id=?", (row[0],)
                ).fetchone()
                if existing:
                    connection.execute(
                        "INSERT INTO chunk_terms(chunk_terms,rowid,terms) VALUES('delete',?,?)",
                        (existing[0], encode_lexical_text(existing[1])),
                    )
                connection.execute(
                    """
                    INSERT INTO chunks(
                        chunk_id, content, metadata_json, document_id, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        content=excluded.content,
                        metadata_json=excluded.metadata_json,
                        document_id=excluded.document_id,
                        updated_at=excluded.updated_at
                    """,
                    row,
                )
                rowid = connection.execute(
                    "SELECT rowid FROM chunks WHERE chunk_id=?", (row[0],)
                ).fetchone()[0]
                connection.execute(
                    "INSERT INTO chunk_terms(rowid,terms) VALUES(?,?)", (rowid, encoded),
                )

    def _set_state(self, state: str, *, source_root: str | None = None) -> None:
        self.initialize()
        with self._connect(write=True) as connection:
            if source_root is not None:
                existing = dict(connection.execute("SELECT key, value FROM chunk_store_state"))
                if (self._state(connection) in {"building", "incomplete"}
                        and existing.get("ingestion_root") not in {None, source_root}):
                    raise KnowledgeNotReadyError("请先使用上次的建库目录完成中断任务")
                connection.execute(
                    "INSERT INTO chunk_store_state(key, value) VALUES ('ingestion_root', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (source_root,),
                )
            connection.executemany(
                "INSERT INTO chunk_store_state(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [("storage_schema", STORAGE_SCHEMA), ("ingestion_state", state)],
            )

    def begin_ingestion(self, *, source_root: str | None = None) -> None:
        self._set_state("building", source_root=source_root)

    def finish_ingestion(self, *, success: bool) -> None:
        self._set_state("ready" if success else "incomplete")

    def complete_pending_ingestion(self, *, source_root: str) -> bool:
        """调用方已核对全部文件清单后，收尾本系统中断的构建。"""
        if not self._path.is_file():
            return False
        with self._connect() as connection:
            pending = self._state(connection) in {"building", "incomplete"}
            if pending:
                scope = connection.execute(
                    "SELECT value FROM chunk_store_state WHERE key='ingestion_root'"
                ).fetchone()
                pending = scope is not None and scope[0] == source_root
        if pending:
            self.finish_ingestion(success=True)
        return pending

    @staticmethod
    def _state(connection: sqlite3.Connection) -> str:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_store_state'"
        ).fetchone()
        if not exists:
            return "uninitialized"
        values = dict(connection.execute("SELECT key, value FROM chunk_store_state"))
        if values.get("storage_schema") != STORAGE_SCHEMA:
            return "uninitialized"
        state = values.get("ingestion_state", "uninitialized")
        if state == "ready" and (
            values.get("lexical_version") != lexical_index_version()
            or not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_terms'"
            ).fetchone()
        ):
            return "incomplete"
        return state if state in {"building", "ready", "incomplete"} else "uninitialized"

    @classmethod
    def _require_ready(cls, connection: sqlite3.Connection) -> None:
        state = cls._state(connection)
        if state != "ready":
            raise KnowledgeNotReadyError(f"Chunk库未就绪（{state}），请完成建库")

    @staticmethod
    def _require_lexical_schema(connection: sqlite3.Connection) -> None:
        version = connection.execute(
            "SELECT value FROM chunk_store_state WHERE key='lexical_version'"
        ).fetchone()
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_terms'"
        ).fetchone()
        if not exists or not version or version[0] != lexical_index_version():
            raise KnowledgeNotReadyError("关键词索引未就绪或分词版本不一致，请重新建库")

    def require_lexical_ready(self) -> bool:
        with self._connect() as connection:
            self._require_ready(connection)
            self._require_lexical_schema(connection)
            return connection.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None

    def search_lexical(
        self, query: str, *, top_k: int = 10, chunk_ids: tuple[str, ...] | None = None,
    ) -> list[KnowledgeDocument]:
        if chunk_ids is not None and not chunk_ids:
            return []
        expression = lexical_match_expression(query)
        with self._connect() as connection:
            self._require_ready(connection)
            self._require_lexical_schema(connection)
            if not expression:
                return []
            if chunk_ids is not None:
                # json_each绑定一个参数，避免大范围超出SQLite变量数量限制。
                rows = connection.execute(
                    "SELECT c.chunk_id,c.content,c.metadata_json,bm25(chunk_terms) AS score "
                    "FROM chunk_terms JOIN chunks c ON c.rowid=chunk_terms.rowid "
                    "WHERE chunk_terms MATCH ? AND c.chunk_id IN (SELECT value FROM json_each(?)) "
                    "ORDER BY score,c.rowid LIMIT ?",
                    (expression, json.dumps(chunk_ids), max(1, min(int(top_k), 100))),
                ).fetchall()
                return [KnowledgeDocument(content=row[1], metadata=json.loads(row[2]), document_id=row[0]) for row in rows]
            rows = connection.execute(
                "SELECT c.chunk_id,c.content,c.metadata_json FROM ("
                "SELECT rowid,bm25(chunk_terms) AS score FROM chunk_terms "
                "WHERE chunk_terms MATCH ? ORDER BY bm25(chunk_terms),rowid LIMIT ?"
                ") hits JOIN chunks c ON c.rowid=hits.rowid ORDER BY hits.score,hits.rowid",
                (expression, max(1, min(int(top_k), 100))),
            ).fetchall()
        return [KnowledgeDocument(content=content, metadata=json.loads(metadata), document_id=chunk_id)
                for chunk_id, content, metadata in rows]

    def get_documents_by_ids(self, chunk_ids: list[str]) -> list[KnowledgeDocument]:
        identifiers = normalize_chunk_ids(chunk_ids)
        if not identifiers:
            return []
        return [KnowledgeDocument(content=chunk.content, metadata=chunk.metadata,
                                  document_id=chunk.chunk_id)
                for chunk in self._get_chunks_by_ids_sync(identifiers)]

    def require_ready(self) -> None:
        with self._connect() as connection:
            self._require_ready(connection)

    def readiness(self) -> dict:
        if not self._path.is_file():
            return {"ready": False, "state": "uninitialized"}
        with self._connect() as connection:
            state = self._state(connection)
            if state != "ready":
                return {"ready": False, "state": state}
            connection.execute("SELECT content, metadata_json FROM chunks LIMIT 1").fetchone()
            count = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
            return {"ready": True, "state": state, "chunk_count": count}

    def list_documents(self) -> list[KnowledgeDocument]:
        with self._connect() as connection:
            self._require_ready(connection)
            rows = connection.execute(
                """
                SELECT chunk_id, content, metadata_json, document_id
                FROM chunks ORDER BY rowid
                """
            ).fetchall()
        return [
            KnowledgeDocument(
                content=str(content or ""),
                metadata=json.loads(metadata_json or "{}"),
                document_id=document_id or chunk_id,
            )
            for chunk_id, content, metadata_json, document_id in rows
        ]

    async def list_chunks(
        self,
        *,
        source_file: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[StoredChunk]:
        return await asyncio.to_thread(
            self._list_chunks_sync,
            source_file,
            offset,
            limit,
        )

    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> list[StoredChunk]:
        identifiers = normalize_chunk_ids(chunk_ids)
        if not identifiers:
            return []
        return await asyncio.to_thread(self._get_chunks_by_ids_sync, identifiers)

    def scope_candidates(self, scope: DocumentScope) -> list[StoredChunk]:
        """只读元数据解析范围；父文档身份取metadata，不依赖旧document_id列语义。"""
        clauses, params = [], []
        if scope.document_id:
            clauses.append("json_extract(metadata_json,'$.document_id') = ?")
            params.append(scope.document_id)
        if scope.source_file:
            field = "replace(json_extract(metadata_json,'$.source_file'),char(92),'/')"
            if "/" in scope.source_file:
                clauses.append(f"{field} = ?")
                params.append(scope.source_file)
            else:
                clauses.append(f"({field} = ? OR substr({field},-?) = ?)")
                params.extend((scope.source_file, len(scope.source_file) + 1, "/" + scope.source_file))
        with self._connect() as connection:
            self._require_ready(connection)
            rows = connection.execute(
                "SELECT chunk_id,metadata_json FROM chunks WHERE " + " AND ".join(clauses) + " ORDER BY rowid",
                params,
            ).fetchall()
        return [StoredChunk(chunk_id=identifier, content="", metadata=json.loads(metadata)) for identifier, metadata in rows]

    def _get_chunks_by_ids_sync(self, identifiers: tuple[str, ...]) -> list[StoredChunk]:
        placeholders = ",".join("?" for _ in identifiers)
        with self._connect() as connection:
            self._require_ready(connection)
            rows = connection.execute(
                f"SELECT chunk_id, content, metadata_json FROM chunks WHERE chunk_id IN ({placeholders})",
                identifiers,
            ).fetchall()
        found = {str(row[0]): StoredChunk(
            chunk_id=str(row[0]), content=str(row[1] or ""), metadata=json.loads(row[2] or "{}"),
        ) for row in rows}
        return [found[identifier] for identifier in identifiers if identifier in found]

    def _list_chunks_sync(
        self,
        source_file: str | None,
        offset: int,
        limit: int | None,
    ) -> list[StoredChunk]:
        query = "SELECT chunk_id, content, metadata_json FROM chunks"
        parameters: list[object] = []
        if source_file:
            query += (
                " WHERE json_extract(metadata_json, '$.source_file') = ?"
                " OR json_extract(metadata_json, '$.source') = ?"
            )
            parameters.extend((source_file, source_file))
        query += " ORDER BY rowid LIMIT ? OFFSET ?"
        parameters.extend((-1 if limit is None else max(1, limit), max(0, offset)))
        with self._connect() as connection:
            self._require_ready(connection)
            rows = connection.execute(query, parameters).fetchall()
        return [
            StoredChunk(
                chunk_id=str(chunk_id),
                content=str(content or ""),
                metadata=ChunkMetadata.from_mapping(json.loads(metadata_json or "{}")),
            )
            for chunk_id, content, metadata_json in rows
        ]


__all__ = ["SQLiteChunkStoreAdapter"]
