from __future__ import annotations

import asyncio
import hashlib
from unittest.mock import AsyncMock

import numpy as np
import pytest
import pytest_asyncio
from fakeredis.aioredis import FakeRedis

from knowledge.contracts import KnowledgeDocument
from knowledge.rag.infrastructure.semantic_cache import RedisSemanticCacheAdapter


class FakeEmbedding:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.vectors = {
            "原问题": [1.0, 0.0],
            "相近问题": [0.96, 0.28],
            "不同问题": [0.9, np.sqrt(0.19)],
            "相反方向": [-1.0, 0.0],
        }

    def embed_query(self, query: str) -> list[float]:
        self.calls.append(query)
        return self.vectors[query]


def query_id(query: str) -> str:
    return hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()


@pytest_asyncio.fixture
async def cache_context():
    async with FakeRedis() as redis_client:
        embedding = FakeEmbedding()
        cache = RedisSemanticCacheAdapter(
            redis_provider=lambda: redis_client,
            embedding_provider=lambda: embedding,
        )
        yield cache, redis_client, embedding


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
async def test_exact_hit_reports_id_without_computing_similarity(cache_context, empty):
    cache, _, embedding = cache_context
    documents = [] if empty else [KnowledgeDocument(content="缓存证据")]
    await cache.set("原问题", documents, top_score=0.99)
    embedding.calls.clear()

    result = await cache.get("原问题")

    assert result.documents == documents
    assert result.cache_tier == "exact"
    assert result.matched_query_id == query_id("原问题")
    assert result.best_similarity is None
    assert embedding.calls == []


@pytest.mark.asyncio
async def test_semantic_hit_reports_cached_query_id_and_actual_similarity(cache_context):
    cache, _, _ = cache_context
    documents = [KnowledgeDocument(content="缓存证据")]
    await cache.set("原问题", documents, top_score=0.99)

    result = await cache.get("相近问题")

    assert result.documents == documents
    assert result.cache_tier == "semantic"
    assert result.matched_query_id == query_id("原问题")
    assert result.best_similarity == pytest.approx(0.96)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [("不同问题", 0.9), ("相反方向", -1.0)],
)
async def test_miss_retains_actual_similarity_without_claiming_a_match(
    cache_context, query, expected
):
    cache, _, _ = cache_context
    await cache.set("原问题", [KnowledgeDocument(content="证据")], top_score=0.99)

    result = await cache.get(query)

    assert result.documents is None
    assert result.cache_tier is None
    assert result.matched_query_id is None
    assert result.best_similarity == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["empty", "expired_vector", "corrupt_vector"])
async def test_missing_or_invalid_vectors_have_no_similarity(cache_context, state):
    cache, redis_client, _ = cache_context
    if state != "empty":
        await cache.set("原问题", [KnowledgeDocument(content="证据")], top_score=0.99)
        vector_key = "rag:v2:semantic:vec:" + query_id("原问题")
        if state == "expired_vector":
            await redis_client.delete(vector_key)
        else:
            await redis_client.set(vector_key, b"bad")

    result = await cache.get("相近问题")

    assert result.documents is None
    assert result.cache_tier is None
    assert result.matched_query_id is None
    assert result.best_similarity is None


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["expired_result", "corrupt_result", "redis_error"])
async def test_failed_result_read_preserves_score_without_claiming_hit(
    cache_context, monkeypatch, state
):
    cache, redis_client, _ = cache_context
    await cache.set("原问题", [KnowledgeDocument(content="证据")], top_score=0.99)
    result_key = "rag:v2:semantic:res:" + query_id("原问题")
    if state == "expired_result":
        await redis_client.delete(result_key)
    elif state == "corrupt_result":
        await redis_client.set(result_key, b"invalid-json")
    else:
        monkeypatch.setattr(
            redis_client, "get", AsyncMock(side_effect=ConnectionError("fake failure"))
        )

    result = await cache.get("相近问题")

    assert result.documents is None
    assert result.cache_tier is None
    assert result.matched_query_id is None
    assert result.best_similarity == pytest.approx(0.96)


@pytest.mark.asyncio
async def test_concurrent_lookups_keep_diagnostics_separate(cache_context):
    cache, _, _ = cache_context
    await cache.set("原问题", [KnowledgeDocument(content="证据")], top_score=0.99)

    hit, miss = await asyncio.gather(
        cache.get("相近问题"), cache.get("不同问题")
    )

    assert hit.cache_tier == "semantic"
    assert hit.best_similarity == pytest.approx(0.96)
    assert miss.cache_tier is None
    assert miss.matched_query_id is None
    assert miss.best_similarity == pytest.approx(0.9)
