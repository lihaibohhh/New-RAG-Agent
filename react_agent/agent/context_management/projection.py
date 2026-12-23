"""对本次模型可见的历史与工具结果执行确定性投影。"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from react_agent.agent.context_management.contracts import (
    HistoricalTurnReference,
    TurnMemory,
)
from react_agent.agent.context_management.segmentation import (
    is_real_human_message,
    segment_current_turn,
    segment_turn_blocks,
)
from react_agent.agent.context_management.turn_memory import turn_id_for_block
from react_agent.agent.context_management.visibility import (
    evidence_view, has_evidence_body, tool_payload_view,
    strip_historical_reference_suffix,
)
from react_agent.agent.tool_flow import (
    decode_retrieval_outcome,
    extract_tool_call_ids,
    is_retrieval_payload,
)


logger = logging.getLogger(__name__)


_MIN_ENVELOPE_CHARS = 256
_LEVELS = ("L0", "L1", "L2", "L3")
_L1_RAG_EXCERPT_CHARS = 240
_L1_WEB_EXCERPT_CHARS = 160
_L2_EXCERPT_CHARS = 120


def project_completed_history(messages: list[Any]) -> list[Any]:
    """将已完成历史投影为用户原文与普通最终回答。"""
    projected: list[Any] = []
    for message in messages:
        if is_real_human_message(message):
            if str(message.content or "").strip():
                projected.append(message)
            continue
        if not isinstance(message, AIMessage):
            continue
        content = str(message.content or "").strip()
        if not content or extract_tool_call_ids(message):
            continue
        projected.append(message.model_copy(
            update={"content": strip_historical_reference_suffix(content)},
        ))
    return projected


def _history_evidence_record(
    memory_record: Any, *, max_excerpt_chars: int | None = None
) -> dict[str, Any]:
    excerpt = memory_record.exact_excerpt
    if max_excerpt_chars is not None:
        excerpt = excerpt[:max_excerpt_chars]
    record: dict[str, Any] = {
        "kind": memory_record.kind,
        "query": memory_record.query,
        "exact_excerpt": excerpt,
        "excerpt_truncated": memory_record.excerpt_truncated
        or len(excerpt) < len(memory_record.exact_excerpt),
    }
    if memory_record.kind == "rag":
        record.update(
            source_file=memory_record.source_file,
            source_page=memory_record.source_page,
            chunk_id=memory_record.chunk_id,
        )
        if memory_record.source_pages:
            record["source_pages"] = list(memory_record.source_pages)
    elif memory_record.kind == "web_search":
        record.update(
            title=memory_record.title,
            url=memory_record.url,
            published_at=memory_record.published_at,
            retrieved_at=memory_record.retrieved_at,
        )
    return record


def _effective_level(memory: TurnMemory, requested: str | None) -> str:
    base_index = _LEVELS.index(memory.compression_level)
    requested_index = _LEVELS.index(requested) if requested in _LEVELS else 0
    level = _LEVELS[max(base_index, requested_index)]
    if level == "L2" and not memory.summary:
        return "L3"
    return level


def _render_historical_assistant_message(
    memory: TurnMemory, *, level: str
) -> str:
    if level == "L3":
        return ""
    if level == "L2":
        return strip_historical_reference_suffix(memory.summary or "")
    if memory.answer_omitted:
        return ""
    return strip_historical_reference_suffix(memory.final_answer or "")


def project_historical_references(
    messages: list[Any],
    turn_memories: list[dict[str, Any]],
    *,
    level_overrides: dict[str, str] | None = None,
) -> tuple[HistoricalTurnReference, ...]:
    """按轮次及实际压缩等级投影证据，不混入问答消息。"""
    references: list[HistoricalTurnReference] = []
    for memory in resolve_historical_turn_memories(messages, turn_memories):
        level = _effective_level(memory, (level_overrides or {}).get(memory.turn_id))
        candidates = memory.evidence
        if level == "L2":
            candidates = candidates[:1]
        elif level == "L3":
            candidates = ()
        evidence = []
        for record in candidates:
            limit = len(record.exact_excerpt)
            if level == "L1":
                limit = (_L1_WEB_EXCERPT_CHARS if record.kind == "web_search"
                         else _L1_RAG_EXCERPT_CHARS)
            elif level == "L2":
                limit = _L2_EXCERPT_CHARS
            excerpt = record.exact_excerpt[:limit]
            if has_evidence_body(excerpt):
                evidence.append(replace(
                    record, exact_excerpt=excerpt,
                    excerpt_truncated=(record.excerpt_truncated
                                       or len(excerpt) < len(record.exact_excerpt)),
                ))
        omitted = memory.evidence_omitted_count + len(memory.evidence) - len(evidence)
        status = "available"
        if level == "L3":
            status = "omitted"
        elif level == "L2":
            status = "summarized"
        elif memory.answer_omitted:
            status = "omitted"
        elif memory.final_answer is None:
            status = "unavailable"
        if evidence or omitted or memory.evidence_omitted or status in {"omitted", "unavailable"}:
            references.append(HistoricalTurnReference(
                turn_id=memory.turn_id, answer_status=status, evidence=tuple(evidence),
                evidence_omitted=memory.evidence_omitted or omitted > 0,
                evidence_omitted_count=omitted,
            ))
    return tuple(references)


def historical_reference_message(
    references: tuple[HistoricalTurnReference, ...],
    *,
    include_locators: bool = True,
    legacy_text: str = "",
) -> HumanMessage | None:
    """仅在请求序列化边界创建具名资料消息；不持久化为用户输入。"""
    if not references and not legacy_text:
        return None
    payload: dict[str, Any] = {
        "context_kind": "historical_reference",
        "turns": [{
            "turn_id": reference.turn_id,
            "answer_status": reference.answer_status,
            "evidence": [evidence_view(_history_evidence_record(record),
                include_locators=include_locators) for record in reference.evidence],
            "evidence_omitted": reference.evidence_omitted,
            "evidence_omitted_count": reference.evidence_omitted_count,
        } for reference in references],
    }
    if legacy_text:
        payload["legacy_source_index"] = legacy_text
    return HumanMessage(name="historical_reference", content=json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), default=str))


def resolve_historical_turn_memories(
    messages: list[Any], turn_memories: list[dict[str, Any]]
) -> tuple[TurnMemory, ...]:
    """按原始轮次顺序解析可用的派生记忆。"""
    memories: dict[str, TurnMemory] = {}
    for raw in turn_memories:
        if not isinstance(raw, dict):
            continue
        try:
            memory = TurnMemory.from_state(raw)
        except (TypeError, ValueError):
            logger.warning("invalid_turn_memory_skipped")
            continue
        memories[memory.turn_id] = memory
    resolved: list[TurnMemory] = []
    for block in segment_turn_blocks(messages):
        if not any(is_real_human_message(message) for message in block):
            continue
        memory = memories.get(turn_id_for_block(block))
        if memory is not None:
            resolved.append(memory)
    return tuple(resolved)


def project_historical_turns(
    messages: list[Any],
    turn_memories: list[dict[str, Any]],
    *,
    level_overrides: dict[str, str] | None = None,
    include_locators: bool = True,
) -> list[Any]:
    """将已完成轮次投影为用户原文与无工具协议的助手历史。

    派生记忆缺失或失效时，逐轮回退到原有的用户消息＋最终回答投影，
    不会把历史 ToolMessage 或 tool_calls 暴露给模型。
    """
    memories = {
        memory.turn_id: memory
        for memory in resolve_historical_turn_memories(messages, turn_memories)
    }
    overrides = level_overrides or {}

    projected: list[Any] = []
    for block in segment_turn_blocks(messages):
        if not any(is_real_human_message(message) for message in block):
            projected.extend(project_completed_history(list(block)))
            continue
        memory = memories.get(turn_id_for_block(block))
        if memory is None:
            projected.extend(project_completed_history(list(block)))
            continue
        projected.append(
            HumanMessage(id=memory.turn_id, name="historical_question",
                content="\n\n".join(memory.user_messages))
        )
        level = _effective_level(memory, overrides.get(memory.turn_id))
        assistant_content = _render_historical_assistant_message(
            memory, level=level
        )
        if assistant_content:
            projected.append(AIMessage(content=assistant_content))
    return projected


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _project_envelope(payload: dict[str, Any], limit: int) -> str:
    data = payload.get("data")
    error = payload.get("error")
    projected: dict[str, Any] = {
        "ok": payload.get("ok"),
        "tool": payload.get("tool"),
        "query": str(payload.get("query") or "")[:120],
        "data": {"preview": "", "context_truncated": True},
        "error": (
            {"code": error.get("code"), "message": str(error.get("message") or "")[:160]}
            if isinstance(error, dict)
            else str(error)[:160] if error is not None else None
        ),
        "meta": {"context_truncated": True},
    }
    preview = _dump(data)
    low, high = 0, len(preview)
    best = 0
    while low <= high:
        middle = (low + high) // 2
        projected["data"]["preview"] = preview[:middle]
        if len(_dump(projected)) <= limit:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    projected["data"]["preview"] = preview[:best]
    encoded = _dump(projected)
    if len(encoded) <= limit:
        return encoded
    error = payload.get("error")
    return _dump(
        {
            "ok": payload.get("ok"),
            "tool": payload.get("tool"),
            "error_code": error.get("code") if isinstance(error, dict) else None,
            "meta": {"context_truncated": True},
        }
    )


def _project_retrieval_payload(
    payload: dict[str, Any], limit: int
) -> str:
    """按当前模型输入预算投影 RAG 正文，并保留可见引用位置。"""
    outcome = decode_retrieval_outcome(payload)
    if outcome is None:
        raise ValueError("payload 不是知识检索结果")
    projected: dict[str, Any] = {
        "ok": payload.get("ok"),
        "tool": payload.get("tool"),
        "query": outcome.query[:160],
        "data": {"results": [], "has_visible_content": False},
        "meta": {
            "result_kind": "knowledge_retrieval",
            "context_truncated": True,
            "retrieval_hit": outcome.retrieval_hit,
            "total_results": outcome.total_results,
            "visible_results": 0,
            "omitted_results": outcome.total_results,
            "has_visible_content": False,
        },
    }
    visible: list[dict[str, Any]] = projected["data"]["results"]
    scope = (payload.get("meta") or {}).get("scope")
    if scope:
        projected["meta"]["scope"] = scope
    data = payload.get("data")
    raw_results = data.get("results") if isinstance(data, dict) else []
    raw_results = raw_results if isinstance(raw_results, list) else []
    entries = [
        (index, evidence, raw_results[index] if index < len(raw_results) and isinstance(raw_results[index], dict) else {})
        for index, evidence in enumerate(outcome.evidence)
    ]
    anchors = sum(raw.get("role") != "neighbor" for _, _, raw in entries)
    # 先给命中分配预算，再尝试补充；展示时仍恢复原来的阅读顺序。
    entries.sort(key=lambda entry: bool(anchors and entry[2].get("role") == "neighbor"))
    positions: dict[int, int] = {}
    anchors_complete = True
    for index, evidence, raw in entries:
        supplement = bool(anchors and raw.get("role") == "neighbor")
        if supplement and not anchors_complete:
            continue
        item: dict[str, Any] = {"chunk_id": evidence.chunk_id}
        for key in (
            "role", "position", "anchor_chunk_id", "supplement_kind", "table_block_id",
            "row_start", "row_end", "total_rows", "next_row_start", "issues",
            "figure_block_id", "vision_generated", "uncertain",
            "offset", "next_offset",
        ):
            if key in raw:
                item[key] = raw[key]
        body = evidence.content
        if raw.get("supplement_kind") in {"table", "page"}:
            item.update(content=body, content_truncated=evidence.content_truncated)
            visible.append(item)
            if len(_dump(projected)) > limit:
                if supplement:
                    visible.pop()
                    continue
                if raw.get("supplement_kind") == "page":
                    item.update(content="页面正文因上下文预算未展示；保持原始锚点和offset，减小max_chars重读。",
                                content_truncated=True, next_offset=raw.get("offset", 0))
                else:
                    item.update(
                        content="表格正文因上下文预算未展示；请用read_internal_evidence(action=table)，传anchor_chunk_id及block_id重新读取所需行。",
                        content_truncated=True,
                        next_row_start=raw.get("row_start", 0),
                    )
                if len(_dump(projected)) > limit:
                    visible.pop()
                    anchors_complete = False
                    continue
            positions[id(item)] = index
            continue
        maximum_excerpt = min(
            len(body), max(0, limit // max(anchors if not supplement else len(entries), 1) // 3)
        )
        low, high = 0, maximum_excerpt
        best = -1
        visible.append(item)
        while low <= high:
            middle = (low + high) // 2
            item["content"] = body[:middle]
            item["content_truncated"] = (
                evidence.content_truncated or middle < len(body)
            )
            projected["meta"]["visible_results"] = len(visible)
            projected["meta"]["omitted_results"] = outcome.total_results - len(
                visible
            )
            if len(_dump(projected)) <= limit:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        if best < 0 or not has_evidence_body(body[:best]):
            visible.pop()
            if not supplement:
                anchors_complete = False
            continue
        item["content"] = body[:best]
        item["content_truncated"] = evidence.content_truncated or best < len(body)
        positions[id(item)] = index
        if not supplement and best < len(body):
            anchors_complete = False

    visible.sort(key=lambda item: positions[id(item)])

    has_visible_content = any(has_evidence_body(item.get("content", "")) for item in visible)
    projected["data"]["has_visible_content"] = bool(has_visible_content)
    projected["meta"].update(
        visible_results=len(visible),
        omitted_results=outcome.total_results - len(visible),
        has_visible_content=bool(has_visible_content),
    )
    if not has_visible_content:
        projected["meta"]["citation_warning"] = (
            "预算下无可见证据正文，不得据此引用或断言检索无结果"
        )
    encoded = _dump(projected)
    if len(encoded) <= limit:
        return encoded
    return _dump(
        {
            "ok": payload.get("ok"),
            "tool": payload.get("tool"),
            "data": {"results": []},
            "meta": {
                "result_kind": "knowledge_retrieval",
                "context_truncated": True,
                "retrieval_hit": outcome.retrieval_hit,
                "omitted_results": outcome.total_results,
                "citation_warning": "预算下无可引用正文",
            },
        }
    )


def project_tool_content(content: str, max_chars: int) -> str:
    """保留结果状态和 RAG 溯源；任何省略均显式标记。"""
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        if len(content) <= max_chars:
            return content
        marker = "\n[工具结果仅为前缀；其余正文因本次模型输入预算被截断]"
        limit = max(max_chars, len(marker))
        projected = content[: max(0, limit - len(marker))] + marker
        return projected if len(projected) < len(content) else content
    if not isinstance(payload, dict):
        if len(content) <= max_chars:
            return content
        marker = "\n[工具结果仅为前缀；其余正文因本次模型输入预算被截断]"
        limit = max(max_chars, len(marker))
        projected = content[: max(0, limit - len(marker))] + marker
        return projected if len(projected) < len(content) else content
    payload = tool_payload_view(payload)
    visible_content = _dump(payload)
    if len(visible_content) <= max_chars:
        return visible_content
    limit = max(max_chars, _MIN_ENVELOPE_CHARS)
    if is_retrieval_payload(payload):
        projected = _project_retrieval_payload(payload, limit)
    else:
        projected = _project_envelope(payload, limit)
    return projected if len(projected) < len(visible_content) else visible_content


def _project_tool_messages_in_range(
    messages: list[Any], *, start: int, stop: int, max_chars: int
) -> tuple[list[Any], int, int]:
    result = list(messages)
    projected_count = 0
    removed_chars = 0
    for index in range(start, stop):
        message = result[index]
        if not isinstance(message, ToolMessage) or not isinstance(
            message.content, str
        ):
            continue
        content = project_tool_content(message.content, max_chars)
        if content == message.content:
            continue
        result[index] = message.model_copy(update={"content": content})
        projected_count += 1
        removed_chars += max(0, len(message.content) - len(content))
    return result, projected_count, removed_chars


def project_current_tool_messages(
    messages: list[Any], *, max_chars: int
) -> tuple[list[Any], int, int]:
    """只投影当前轮工具正文，保留调用与结果消息外壳。"""
    current_start = len(segment_current_turn(messages).completed)
    return _project_tool_messages_in_range(
        messages, start=current_start, stop=len(messages), max_chars=max_chars
    )


def project_completed_tool_messages(
    messages: list[Any], *, max_chars: int
) -> tuple[list[Any], int, int]:
    """只投影已完成轮次的工具正文，不触碰当前轮。"""
    current_start = len(segment_current_turn(messages).completed)
    return _project_tool_messages_in_range(
        messages, start=0, stop=current_start, max_chars=max_chars
    )


__all__ = [
    "project_completed_history",
    "project_completed_tool_messages",
    "project_current_tool_messages",
    "project_historical_turns",
    "project_historical_references",
    "historical_reference_message",
    "project_tool_content",
    "resolve_historical_turn_memories",
]
