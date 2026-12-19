"""模型证据视图：隐藏内部诊断，保留来源、内容限制和必要定位参数。"""

from __future__ import annotations

from typing import Any
import re


_LOCATORS = frozenset({
    "chunk_id", "anchor_chunk_id", "block_id", "figure_block_id", "table_block_id",
})
_EVIDENCE_FIELDS = frozenset({
    "source", "source_file", "page", "source_page", "source_pages", "doc_type",
    "kind", "title", "content", "excerpt", "exact_excerpt", "query", "queries",
    "excerpt_truncated", "content_truncated", "truncated", "context_truncated",
    "quality_state", "issues", "vision_generated", "uncertain", "uncertainties",
    "row_start", "row_end", "total_rows", "next_row_start", "row_count",
    "column_count", "header_preview", "row_label_preview", "position",
    "role", "supplement_kind", "url", "published_date", "published_at", "retrieved_at",
    "retrieval_status",
})
_VISIBLE_META = frozenset({
    "result_kind", "has_relevant_content", "has_visible_content", "retrieval_hit",
    "truncated", "context_truncated", "total_results", "visible_results",
    "omitted_results", "total_items", "visible_items", "citation_warning", "executed",
})
_DIAGNOSTIC_META = frozenset({
    "timings", "cache_hit", "cache_tier", "matched_query_id", "best_similarity",
    "top_score", "candidates_count", "reranked_count", "vision", "original_chars",
})


def evidence_view(record: dict[str, Any], *, include_locators: bool = True) -> dict[str, Any]:
    """只投影结构化证据字段，不修改正文或原始记录。"""
    fields = _EVIDENCE_FIELDS | _LOCATORS if include_locators else _EVIDENCE_FIELDS
    visible = {key: value for key, value in record.items() if key in fields}
    if not include_locators:
        for key in ("content", "excerpt", "exact_excerpt"):
            if isinstance(visible.get(key), str):
                visible[key] = _without_read_instructions(visible[key])
    return visible


def _without_read_instructions(text: str) -> str:
    """移除本项目生成的续读包装，来源和原始业务正文保持不变。"""
    text = re.sub(r"^\[相邻(上文|下文)，关联命中 [^\]\n]+\]", r"[相邻\1]", text)
    first_line = text.split("\n", 1)[0]
    if not first_line.startswith("[来源：") or "；关联命中 " not in first_line:
        return text
    text = re.sub(r"^(\[来源：[^\n]+)；关联命中 [^\]\n]+\]", r"\1]", text)
    return "\n".join(line for line in text.split("\n") if not line.startswith((
        "再次读取使用原始anchor_chunk_id=", "继续读取可调用",
    )))


def tool_payload_view(payload: dict[str, Any], *, include_locators: bool = True) -> dict[str, Any]:
    """仅识别知识证据协议；其他工具的业务数据（如SQL列名）原样保留。"""
    result = dict(payload)
    meta = payload.get("meta")
    meta = meta if isinstance(meta, dict) else {}
    kind = meta.get("result_kind")
    data = payload.get("data")
    legacy_retrieval = (
        isinstance(data, dict) and isinstance(data.get("results"), list)
        and ("has_relevant_content" in data or "has_relevant_content" in meta
             or "retrieval_hit" in meta)
    )
    if kind not in {"knowledge_retrieval", "evidence_catalog", "figure_reference"} and not legacy_retrieval:
        if "meta" in payload:
            result["meta"] = {key: value for key, value in meta.items()
                              if key not in _DIAGNOSTIC_META}
        return result
    result["meta"] = {key: value for key, value in meta.items() if key in _VISIBLE_META}
    if not isinstance(data, dict):
        return result
    visible = {key: value for key, value in data.items() if key in {
        "has_relevant_content", "has_visible_content", "note", "context_truncated",
    }}
    for key in ("results", "items"):
        if isinstance(data.get(key), list):
            visible[key] = [evidence_view(item, include_locators=include_locators)
                            for item in data[key] if isinstance(item, dict)]
    if isinstance(data.get("image_reference"), dict):
        visible["image_reference"] = evidence_view(
            data["image_reference"], include_locators=include_locators,
        )
    if not include_locators and kind == "evidence_catalog":
        visible["note"] = "仅为页内图表目录，不是图表内容证据。"
    elif not include_locators and kind == "figure_reference":
        visible["note"] = "仅为图片引用，图中事实以本次实际可见原图为准。"
    result["data"] = visible
    return result
