"""Chroma 仅召回 ID，正文与溯源元数据从 SQLite 批量读取。"""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from knowledge.contracts import KnowledgeDocument, KnowledgeNotReadyError
from knowledge.foundation.vector_index import COLLECTION_NAME, VECTOR_FORMAT, VECTOR_FORMAT_KEY
from knowledge.rag.contracts import ChunkStorePort
from knowledge.rag.infrastructure.chroma import validate_chroma_directory


class ChromaCandidateRetriever:
    def __init__(
        self, *, chroma_dir: str, top_k: int,
        embedding_provider: Callable[[], Any], store: ChunkStorePort,
    ) -> None:
        self._chroma_dir = chroma_dir
        self._top_k = max(1, min(int(top_k), 100))
        self._embedding_provider = embedding_provider
        self._store = store
        self._collection: Any | None = None
        self._lock = threading.Lock()

    def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        with self._lock:
            if self._collection is None:
                import chromadb
                from chromadb.config import Settings
                path = str(validate_chroma_directory(self._chroma_dir))
                collection = chromadb.PersistentClient(
                    path=path, settings=Settings(anonymized_telemetry=False),
                ).get_collection(
                    COLLECTION_NAME, embedding_function=None,
                )
                if (collection.metadata or {}).get(VECTOR_FORMAT_KEY) != VECTOR_FORMAT:
                    raise KnowledgeNotReadyError("向量索引格式不匹配，请重新建库")
                self._collection = collection
        return self._collection

    def retrieve(self, query: str, *, chunk_ids: tuple[str, ...] | None = None) -> list[KnowledgeDocument]:
        if chunk_ids is not None and not chunk_ids:
            return []
        self._store.require_ready()
        collection = self._get_collection()
        count = collection.count()
        if not count:
            return []
        embedding = self._embedding_provider().embed_query(query)
        scope_args = {"ids": list(chunk_ids)} if chunk_ids is not None else {}
        result = collection.query(
            query_embeddings=[embedding], n_results=min(self._top_k, count, len(chunk_ids) if chunk_ids is not None else count), include=[],
            **scope_args,
        )
        identifiers = [str(identifier) for identifier in (result.get("ids") or [[]])[0]]
        documents = self._store.get_documents_by_ids(identifiers)
        if len(documents) != len(identifiers):
            raise KnowledgeNotReadyError("向量索引与正文库不一致，请完成建库")
        return documents

    def warmup(self) -> None:
        self._store.require_ready()
        self._get_collection()
        self._embedding_provider().embed_query("知识库检索预热")

    async def close(self) -> None:
        with self._lock:
            self._collection = None
