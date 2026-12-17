"""检索输入与证据正文的隔离边界。"""
from knowledge.contracts import KnowledgeDocument
from knowledge.foundation.retrieval_text import retrieval_text


def test_text_and_table_keep_context_and_numbers():
    content = "[来源 p1 原生引用] 来源\n[同页章节 p1 版面关联，待核验] 行业\n20%"
    for kind in ("text", "table"):
        assert retrieval_text(KnowledgeDocument(content=content, metadata={"doc_type": kind})) == content


def test_image_without_own_text_keeps_context_fallback():
    content = "[同页章节 p1 版面关联，待核验] 行业\n[来源 p1 原生引用] 来源"
    assert retrieval_text(KnowledgeDocument(content=content, metadata={"doc_type": "image"})) == content


def test_captionless_axis_labels_do_not_lose_the_only_section_theme():
    content = "[同页章节 p1 版面关联，待核验] ERP全链路一体化\n平台数量\n系统数量\n1\n2\n3"
    assert retrieval_text(KnowledgeDocument(content=content, metadata={"doc_type": "image"})) == content
