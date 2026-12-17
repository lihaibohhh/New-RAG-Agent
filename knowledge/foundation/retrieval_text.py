"""建库向量与在线精排共用的图片检索输入；完整证据正文不改写。"""

from __future__ import annotations

import re

from knowledge.contracts import KnowledgeDocument


def compact_image_text(content: str) -> str:
    """移除包装来源/共享章节行，折叠重复图题，保留OCR顺序及数值。"""
    lines, titles = [], set()
    for line in content.splitlines():
        value = line.strip()
        if value.startswith(("[来源 ", "[同页章节 ")):
            continue
        if value.startswith("[图题 "):
            value = re.sub(r"^\[图题[^\]]*\]\s*", "", value)
            if value in titles:
                continue
            titles.add(value)
        if value:
            lines.append(value)
    return "\n".join(lines) or content


def retrieval_text(document: KnowledgeDocument) -> str:
    """只精简图片评分输入；文字、表格及无自身内容的图片保留原文。"""
    if document.metadata.doc_type != "image":
        return document.content
    # 无独立图题时，共享章节可能是OCR轴标签之外唯一的主题，保守保留。
    if not any(line.strip().startswith("[图题 ") for line in document.content.splitlines()):
        return document.content
    return compact_image_text(document.content)
