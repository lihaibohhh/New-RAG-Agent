"""仅在 RAG 模块内部流转的数据契约。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from knowledge.contracts import (
    DocumentScope,
    KnowledgeDocument,
    KnowledgeValidationError,
    StoredChunk,
    WarmupStatus,
)


@dataclass(frozen=True)
class RetrievalRequest:
    """一次在线检索用例的规范化请求。"""

    query: str
    top_k: int = 3
    filters: dict[str, Any] | None = None

    def normalized(self) -> "RetrievalRequest":
        query = (self.query or "").strip()
        if not query:
            raise KnowledgeValidationError("检索词不能为空")
        try:
            top_k = int(self.top_k)
        except (TypeError, ValueError) as exc:
            raise KnowledgeValidationError("top_k 必须是整数") from exc
        return RetrievalRequest(
            query=query,
            top_k=max(1, min(top_k, 10)),
            filters=dict(self.filters or {}) or None,
        )


@dataclass(frozen=True)
class CandidateRetrievalTrace:
    """BM25、向量与融合阶段的 RAG 内部候选快照。"""

    retrieval_mode: str
    bm25_candidates: tuple[KnowledgeDocument, ...] = ()
    vector_candidates: tuple[KnowledgeDocument, ...] = ()
    fusion_candidates: tuple[KnowledgeDocument, ...] = ()
    filtered_candidates: tuple[KnowledgeDocument, ...] = ()
    degraded_sources: tuple[str, ...] = ()
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheLookupResult:
    """一次缓存查找的文档与专属诊断；空列表表示命中空结果缓存。"""

    documents: list[KnowledgeDocument] | None = None
    cache_tier: Literal["exact", "semantic"] | None = None
    matched_query_id: str | None = None
    best_similarity: float | None = None


class SemanticCachePort(Protocol):
    async def get(self, query: str) -> CacheLookupResult: ...

    async def set(
        self,
        query: str,
        documents: list[KnowledgeDocument],
        *,
        top_score: float,
    ) -> None: ...

    async def clear(self) -> None: ...


class RerankerPort(Protocol):
    async def rerank(
        self,
        query: str,
        documents: list[KnowledgeDocument],
        *,
        top_n: int,
    ) -> tuple[list[KnowledgeDocument], float]: ...

    async def warmup(self) -> None: ...


class TitleEvidenceResolverPort(Protocol):
    async def resolve(
        self, query: str, documents: list[KnowledgeDocument], *, top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[KnowledgeDocument]: ...


class WarmupServicePort(Protocol):
    async def warmup(self) -> WarmupStatus: ...


class VectorCandidateRetrieverPort(Protocol):
    def retrieve(self, query: str, *, chunk_ids: tuple[str, ...] | None = None) -> list[KnowledgeDocument]: ...

    def warmup(self) -> None: ...


class Bm25CandidateRetrieverPort(Protocol):
    def prepare(self) -> bool: ...

    def retrieve(self, query: str, *, chunk_ids: tuple[str, ...] | None = None) -> list[KnowledgeDocument]: ...

    def invalidate(self) -> None: ...

    async def close(self) -> None: ...


class DocumentCorpusPort(Protocol):
    def list_documents(self) -> list[KnowledgeDocument]: ...


class ChunkCorpusPort(DocumentCorpusPort, Protocol):
    def prepare(self) -> None: ...


class ChunkReaderPort(Protocol):
    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> list[StoredChunk]: ...

    async def list_chunks(
        self,
        *,
        source_file: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[StoredChunk]: ...


class ChunkStorePort(DocumentCorpusPort, ChunkReaderPort, Protocol):
    def require_ready(self) -> None: ...

    def readiness(self) -> dict: ...

    def require_lexical_ready(self) -> bool: ...

    def search_lexical(self, query: str, *, top_k: int = 10, chunk_ids: tuple[str, ...] | None = None) -> list[KnowledgeDocument]: ...

    def scope_candidates(self, scope: DocumentScope) -> list[StoredChunk]: ...

    def get_documents_by_ids(self, chunk_ids: list[str]) -> list[KnowledgeDocument]: ...


__all__ = [
    "CacheLookupResult",
    "Bm25CandidateRetrieverPort",
    "CandidateRetrievalTrace",
    "ChunkCorpusPort",
    "ChunkReaderPort",
    "ChunkStorePort",
    "DocumentCorpusPort",
    "RerankerPort",
    "RetrievalRequest",
    "SemanticCachePort",
    "VectorCandidateRetrieverPort",
    "WarmupServicePort",
]
