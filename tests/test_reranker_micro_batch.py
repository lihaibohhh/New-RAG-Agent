from __future__ import annotations

import asyncio
import threading

from knowledge.contracts import KnowledgeDocument
from knowledge.rag.infrastructure.reranker import (
    RerankerProviderAdapter,
    _score_with_gate,
)


class _RecordingReranker:
    def __init__(self) -> None:
        self.batches: list[list[tuple[str, str]]] = []

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.batches.append(list(pairs))
        return [float(int(content.removeprefix("doc-"))) for _, content in pairs]


def _documents(count: int) -> list[KnowledgeDocument]:
    return [
        KnowledgeDocument(content=f"doc-{index}", metadata={"chunk_id": str(index)})
        for index in range(count)
    ]


def test_score_with_gate_splits_pairs_and_preserves_score_order() -> None:
    reranker = _RecordingReranker()
    pairs = [("query", f"doc-{index}") for index in range(5)]

    scores, _queue_wait, _inference_elapsed, pending, batch_count = (
        _score_with_gate(reranker, pairs, threading.BoundedSemaphore(1), 2)
    )

    assert [len(batch) for batch in reranker.batches] == [2, 2, 1]
    assert scores == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert pending == 1
    assert batch_count == 3


def test_adapter_rerank_keeps_global_sorting_across_micro_batches() -> None:
    model = _RecordingReranker()
    adapter = RerankerProviderAdapter(
        device="cpu",
        inference_concurrency=1,
        batch_size=2,
        threshold=-1.0,
    )
    adapter._model = model

    ranked, top_score = asyncio.run(
        adapter.rerank("query", _documents(5), top_n=3)
    )

    assert [len(batch) for batch in model.batches] == [2, 2, 1]
    assert [document.metadata.chunk_id for document in ranked] == ["4", "3", "2"]
    assert top_score == 4.0
    assert [doc.metadata.retrieval_score for doc in ranked] == [4.0, 3.0, 2.0]


def test_image_scoring_input_is_compact_but_evidence_is_original():
    raw = "[图题 p1 原生引用] 统计图\n[来源 p1 原生引用] 来源\n[同页章节 p1 版面关联，待核验] 章节\n图内数值20%"
    document = KnowledgeDocument(content=raw, metadata={"chunk_id": "image", "doc_type": "image", "source_file": "report.pdf"})
    class Model:
        def score(self, pairs):
            assert pairs == [("问题", "统计图\n图内数值20%")]
            return [.9]
    adapter = RerankerProviderAdapter(device="cpu", inference_concurrency=1, batch_size=1)
    adapter._model = Model()
    ranked, _ = asyncio.run(adapter.rerank("问题", [document], top_n=1))
    assert ranked[0].content == raw and ranked[0].metadata.source_file == "report.pdf"
