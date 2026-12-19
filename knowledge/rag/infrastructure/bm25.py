"""SQLite FTS5 持久化 BM25 召回；请求路径不扫描语料或建立索引。"""
from __future__ import annotations

from knowledge.contracts import KnowledgeDocument
from knowledge.foundation.lexical import tokenize_lexical_text
from knowledge.rag.contracts import ChunkStorePort


class SQLiteBm25CandidateRetrieverAdapter:
    def __init__(self, *, store: ChunkStorePort, top_k: int = 10) -> None:
        self._store = store
        self._top_k = max(1, min(int(top_k), 100))

    def prepare(self) -> bool:
        ready = self._store.require_lexical_ready()
        if ready:
            tokenize_lexical_text("知识库检索预热")
        return ready

    def retrieve(self, query: str, *, chunk_ids: tuple[str, ...] | None = None) -> list[KnowledgeDocument]:
        kwargs = {"chunk_ids": chunk_ids} if chunk_ids is not None else {}
        return self._store.search_lexical(query, top_k=self._top_k, **kwargs)

    def invalidate(self) -> None:
        """索引随正文事务提交；不存在需要失效的进程内或 Redis 索引。"""

    async def close(self) -> None:
        """每次查询独立打开并关闭只读连接，无后台任务。"""
