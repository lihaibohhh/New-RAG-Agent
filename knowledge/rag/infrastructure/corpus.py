"""读取正式Chunk语料；请求路径不创建数据库或执行迁移。"""
from __future__ import annotations

from knowledge.contracts import KnowledgeDocument, StoredChunk, normalize_chunk_ids
from knowledge.rag.contracts import ChunkStorePort


class ChunkCorpusAdapter:
    """直接读取已完成的SQLite语料，不持有建库写锁。"""

    def __init__(self, *, store: ChunkStorePort) -> None:
        self._store = store

    def prepare(self) -> None:
        self._store.require_ready()

    def readiness(self) -> dict:
        return self._store.readiness()

    def list_documents(self) -> list[KnowledgeDocument]:
        return self._store.list_documents()

    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> list[StoredChunk]:
        identifiers = normalize_chunk_ids(chunk_ids)
        if not identifiers:
            return []
        return await self._store.get_chunks_by_ids(identifiers)

    async def list_chunks(
        self, *, source_file: str | None = None, offset: int = 0,
        limit: int | None = None,
    ) -> list[StoredChunk]:
        return await self._store.list_chunks(source_file=source_file, offset=offset, limit=limit)
