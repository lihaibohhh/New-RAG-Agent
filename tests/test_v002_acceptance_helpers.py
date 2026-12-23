"""验收输入变换必须保留数据，精排后必须返回原始正文。"""

from dataclasses import replace

import pytest

from knowledge.contracts import KnowledgeDocument
from tests.manual.probe_v002_embedding import ImageTextReranker, compact_image_text


def test_compact_input_preserves_ocr_numbers_and_repeated_axis_labels():
    raw = ("[图题 p33 版面关联，待核验] 平台数量\n[来源 p33 版面关联，待核验] 研究机构\n"
           "[同页章节 p33 版面关联，待核验] 全页通用章节\n"
           "[图题 p33 版面关联，待核验] 平台数量\n2023\n~2\n0\n2025\n~4\n0")
    compact = compact_image_text(raw)
    assert compact == "平台数量\n2023\n~2\n0\n2025\n~4\n0"


def test_source_word_in_ordinary_body_is_not_removed():
    raw = "数据来源的变化会影响统计口径\n[来源 p1 原生引用] 出版机构"
    assert compact_image_text(raw) == "数据来源的变化会影响统计口径"


@pytest.mark.asyncio
async def test_image_reranker_returns_original_content_and_new_score():
    original = KnowledgeDocument(content="[来源 p1 原生引用] 来源\n图内数据20%",
                                 metadata={"chunk_id": "image", "doc_type": "image", "source_file": "report.pdf"})
    text = KnowledgeDocument(content="正文保持不变", metadata={"chunk_id": "text", "doc_type": "text"})

    class Provider:
        async def rerank(self, query, documents, *, top_n):
            assert documents[0].content == "图内数据20%"
            assert documents[1] == text
            ranked = replace(documents[0], metadata=replace(documents[0].metadata, retrieval_score=.9))
            return [ranked], .9

    ranked, score = await ImageTextReranker(Provider()).rerank("数据", [original, text], top_n=1)
    assert ranked[0].content == original.content
    assert ranked[0].metadata.source_file == "report.pdf" and ranked[0].metadata.chunk_id == "image"
    assert ranked[0].metadata.retrieval_score == score == .9


@pytest.mark.asyncio
async def test_acceptance_rejects_reranker_fallback():
    class Provider:
        async def rerank(self, query, documents, *, top_n):
            return documents, 0.0

    document = KnowledgeDocument(content="图内数据", metadata={"chunk_id": "image", "doc_type": "image"})
    with pytest.raises(RuntimeError, match="reranker_fallback_detected"):
        await ImageTextReranker(Provider()).rerank("数据", [document], top_n=1)
