from __future__ import annotations

import pytest

from knowledge.contracts import KnowledgeDocument
from knowledge.rag.application import RetrievalApplicationService
from knowledge.rag.contracts import CacheLookupResult


class FailingVector:
    def retrieve(self, _query: str):
        raise RuntimeError("hnsw unavailable")

    def list_documents(self):
        return []

    def warmup(self) -> None:
        raise RuntimeError("hnsw unavailable")


class FakeBm25:
    def __init__(self, document: KnowledgeDocument) -> None:
        self._document = document

    def retrieve(self, _query: str):
        return [self._document]

    def prepare(self) -> bool:
        return True

    def invalidate(self) -> None:
        return None

    async def close(self) -> None:
        return None


class FakeCache:
    async def get(self, _query: str):
        return CacheLookupResult()

    async def set(self, _query: str, _documents, *, top_score: float) -> None:
        return None


class FakeReranker:
    async def rerank(self, _query, documents, *, top_n):
        return documents[:top_n], 0.0

    async def warmup(self) -> None:
        return None


@pytest.mark.asyncio
async def test_hybrid_retrieval_degrades_to_bm25_when_hnsw_fails() -> None:
    document = KnowledgeDocument(
        content="BM25 仍可返回的证据",
        metadata={"source_file": "report.pdf", "chunk_id": "chunk-1"},
    )
    service = RetrievalApplicationService(
        cache=FakeCache(),
        vector_retriever=FailingVector(),
        bm25_retriever=FakeBm25(document),
        reranker=FakeReranker(),
    )

    result = await service.search("测试")

    assert result.chunks[0].content == document.content
    assert result.chunks[0].chunk_id == "chunk-1"
