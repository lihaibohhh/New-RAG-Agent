"""模型证据视图：隐藏内部诊断，保留来源、内容限制和必要定位参数。"""

from __future__ import annotations

from typing import Any
import json
import re


def strip_historical_reference_suffix(text: str) -> str:
    """只移除旧版应用证据包装组成的完整尾部；普通引用和JSON保持原样。"""
    match = re.search(r"(?m)^【该历史轮次的工具证据（L[0-3]）：[^\n]*】\s*$", text)
    if match is None:
        return text
    if not text[:match.start()].strip():
        return text
    found_record = False
    for line in text[match.end():].splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"【该历史轮次另有.*工具证据未纳入模型记忆；不得据此断言其内容】", line):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            return text
        if not isinstance(record, dict) or record.get("kind") not in {"rag", "web_search", "other"} or not isinstance(record.get("exact_excerpt"), str):
            return text
        found_record = True
    return text[:match.start()].rstrip() if found_record else text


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
    "offset", "next_offset",
})
_VISIBLE_META = frozenset({
    "result_kind", "has_relevant_content", "has_visible_content", "retrieval_hit",
    "truncated", "context_truncated", "total_results", "visible_results",
    "omitted_results", "total_items", "visible_items", "citation_warning", "executed",
    "scope",
})
_DIAGNOSTIC_META = frozenset({
    "timings", "cache_hit", "cache_tier", "matched_query_id", "best_similarity",
    "top_score", "candidates_count", "reranked_count", "vision", "original_chars",
})
_SOURCE_FIELDS = frozenset({"source", "source_file", "page", "source_page", "source_pages"})
_TEXT_FIELDS = ("content", "excerpt", "exact_excerpt")


def source_prefix(record: dict[str, Any]) -> str:
    """从内部元数据生成一次来源前缀，不从正文反向解析元数据。"""
    source = record.get("source") or record.get("source_file")
    if not source:
        return ""
    raw_pages = record.get("source_pages")
    pages = sorted({p for p in raw_pages if type(p) is int and p > 0}) if isinstance(raw_pages, (list, tuple)) else []
    page = record.get("page") or record.get("source_page")
    if not pages and type(page) is int and page > 0:
        pages = [page]
    label = "、".join(map(str, pages))
    return f"[来源：{source}" + (f" 第{label}页]" if label else "]")


def has_evidence_body(text: str) -> bool:
    """来源前缀或其截断残片不构成可见正文。"""
    if text.startswith("[来源："):
        prefix, separator, body = text.partition("\n")
        return bool(separator and prefix.endswith("]") and body.strip() not in {"", "...", "…"})
    return bool(text.strip())


def inline_source(record: dict[str, Any]) -> dict[str, Any]:
    """模型视图仅用段首来源；目录和图片引用也只展示一次定位来源。"""
    visible = {key: value for key, value in record.items() if key not in _SOURCE_FIELDS}
    prefix = source_prefix(record)
    for key in _TEXT_FIELDS:
        if key not in record or not isinstance(record[key], str):
            continue
        text = record[key]
        if not has_evidence_body(text):
            visible[key] = text if text.startswith("[来源：") else ""
        elif prefix and not text.startswith("[来源："):
            visible[key] = f"{prefix}\n{text}"
        return visible
    if prefix:
        # 目录/图片引用不是正文证据，保留定位来源即可。
        visible["content"] = prefix
    return visible


def evidence_view(record: dict[str, Any], *, include_locators: bool = True) -> dict[str, Any]:
    """只投影结构化证据字段，不修改正文或原始记录。"""
    fields = _EVIDENCE_FIELDS | _LOCATORS if include_locators else _EVIDENCE_FIELDS
    visible = {key: value for key, value in record.items() if key in fields}
    if not include_locators:
        for key in ("content", "excerpt", "exact_excerpt"):
            if isinstance(visible.get(key), str):
                visible[key] = _without_read_instructions(visible[key])
    return inline_source(visible)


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
    visible_meta = _VISIBLE_META | _LOCATORS if include_locators else _VISIBLE_META
    result["meta"] = {key: value for key, value in meta.items() if key in visible_meta}
    if not include_locators and isinstance(result["meta"].get("scope"), dict):
        result["meta"]["scope"] = {key: value for key, value in result["meta"]["scope"].items()
                                   if key != "document_id"}
    if not isinstance(data, dict):
        return result
    visible = {key: value for key, value in data.items() if key in {
        "has_relevant_content", "has_visible_content", "note", "context_truncated",
    }}
    for key in ("results", "items"):
        if isinstance(data.get(key), list):
            visible[key] = [evidence_view(item, include_locators=include_locators)
                            for item in data[key] if isinstance(item, dict)]
            if key == "results":
                before = len(visible[key])
                visible[key] = [item for item in visible[key]
                                if has_evidence_body(str(item.get("content") or ""))]
                removed = before - len(visible[key])
                if removed:
                    result["meta"].update(
                        retrieval_hit=bool(data.get("has_relevant_content", before)),
                        total_results=int(meta.get("total_results", before + int(meta.get("omitted_results", 0)))),
                        omitted_results=int(meta.get("omitted_results", 0)) + removed,
                        visible_results=len(visible[key]),
                        has_visible_content=bool(visible[key]),
                        citation_warning="来源前缀没有可用正文，不得作为作答证据。",
                    )
                    visible["has_visible_content"] = bool(visible[key])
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
