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
    documents = (
        []
        if empty
        else [KnowledgeDocument(content="缓存证据", metadata={"score": 0.99})]
    )
    await cache.set("原问题", documents, top_score=0.99)
    embedding.calls.clear()

    result = await cache.get("原问题")

    assert result.documents == documents
    assert result.cache_tier == "exact"
    assert result.matched_query_id == query_id("原问题")
    assert result.best_similarity is None
    assert embedding.calls == []


@pytest.mark.asyncio
async def test_semantic_hit_reports_cached_query_id_and_actual_similarity(
    cache_context,
):
    cache, _, _ = cache_context
    documents = [KnowledgeDocument(content="缓存证据", metadata={"score": 0.99})]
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
    await cache.set(
        "原问题",
        [KnowledgeDocument(content="证据", metadata={"score": 0.99})],
        top_score=0.99,
    )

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
        await cache.set(
            "原问题",
            [KnowledgeDocument(content="证据", metadata={"score": 0.99})],
            top_score=0.99,
        )
        vector_key = "rag:v3:semantic:vec:" + query_id("原问题")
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
    await cache.set(
        "原问题",
        [KnowledgeDocument(content="证据", metadata={"score": 0.99})],
        top_score=0.99,
    )
    result_key = "rag:v3:semantic:res:" + query_id("原问题")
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
    await cache.set(
        "原问题",
        [KnowledgeDocument(content="证据", metadata={"score": 0.99})],
        top_score=0.99,
    )

    hit, miss = await asyncio.gather(cache.get("相近问题"), cache.get("不同问题"))

    assert hit.cache_tier == "semantic"
    assert hit.best_similarity == pytest.approx(0.96)
    assert miss.cache_tier is None
    assert miss.matched_query_id is None
    assert miss.best_similarity == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_each_chunk_score_controls_cache_and_multiple_queries_coexist(
    cache_context,
):
    cache, _, _ = cache_context
    documents = [
        KnowledgeDocument(
            content=f"正文-{i}", metadata={"chunk_id": str(i), "score": score}
        )
        for i, score in enumerate((0.9, 0.49, 0.5))
    ]
    # 最高分参数不代替单块 score；即使 top_score 为 0，已评分合格块仍可缓存。
    await cache.set("原问题", documents, top_score=0.0)
    second = [
        KnowledgeDocument(
            content="另一轮结果", metadata={"chunk_id": "other", "score": 0.8}
        )
    ]
    await cache.set("不同问题", second, top_score=0.99)
    first_hit = await cache.get("原问题")
    second_hit = await cache.get("不同问题")
    assert [doc.metadata.chunk_id for doc in first_hit.documents] == ["0", "2"]
    assert second_hit.documents == second
    assert first_hit.cache_tier == second_hit.cache_tier == "exact"


@pytest.mark.asyncio
async def test_highest_score_does_not_admit_unscored_or_invalid_chunks(cache_context):
    cache, redis_client, _ = cache_context
    docs = [
        KnowledgeDocument(content="缺失分数"),
        *[
            KnowledgeDocument(content="无效/低分", metadata={"score": score})
            for score in (0.49, float("nan"), float("inf"))
        ],
    ]
    await cache.set("原问题", docs, top_score=0.999)
    assert (await cache.get("原问题")).documents is None
    assert not [key async for key in redis_client.scan_iter("rag:v3:*")]
