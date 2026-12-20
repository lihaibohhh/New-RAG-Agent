"""工具结果裁剪、批次统计与动态执行。"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode

from agent_tools.contracts.results import decode_tool_result, tool_error
from knowledge.contracts import SourceReference
from react_agent.agent.contracts.dependencies import (
    AgentDependencies,
    ToolCapability,
)
from react_agent.agent.contracts.state import State
from react_agent.agent.policies import TerminationReason
from react_agent.agent.tool_flow.protocol import (
    extract_recent_tool_messages,
    extract_tool_call_ids,
    find_last_real_human_index,
    get_tool_call_name,
    repair_and_validate_tool_results,
)
from react_agent.agent.time import now_iso_in_timezone


logger = logging.getLogger(__name__)


_RETRIEVAL_RESULT_KIND = "knowledge_retrieval"
_MIN_VISIBLE_CONTENT_CHARS = 24


@dataclass(frozen=True)
class EvidenceItem:
    """Agent 从知识检索工具结果中读取的单条证据。"""

    content: str
    source_file: str
    source_page: int | None
    chunk_id: str
    content_truncated: bool = False
    source_pages: tuple[int, ...] = ()


@dataclass(frozen=True)
class RetrievalOutcome:
    """Agent 使用的知识检索结果视图。"""

    ok: bool
    executed: bool
    query: str
    has_relevant_content: bool | None
    retrieval_hit: bool
    evidence: tuple[EvidenceItem, ...]
    total_results: int
    error_code: str | None


def is_retrieval_payload(payload: dict[str, Any]) -> bool:
    """识别知识检索结果；旧 Checkpoint 按检索语义字段兼容。"""
    meta = payload.get("meta")
    meta = meta if isinstance(meta, dict) else {}
    if meta.get("result_kind") == _RETRIEVAL_RESULT_KIND:
        return True
    data = payload.get("data")
    return (
        isinstance(data, dict)
        and isinstance(data.get("results"), list)
        and (
            "has_relevant_content" in meta
            or "retrieval_hit" in meta
            or "has_relevant_content" in data
        )
    )


def decode_retrieval_outcome(content: Any) -> RetrievalOutcome | None:
    """把知识检索 ToolResult 转成 Agent 内部可直接消费的结果。"""
    payload = content if isinstance(content, dict) else decode_tool_result(content)
    if not is_retrieval_payload(payload):
        return None

    meta = payload.get("meta")
    meta = meta if isinstance(meta, dict) else {}
    data = payload.get("data")
    data = data if isinstance(data, dict) else {}
    raw_results = data.get("results")
    raw_results = raw_results if isinstance(raw_results, list) else []

    evidence: list[EvidenceItem] = []
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        page = raw.get("source_page", raw.get("page"))
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            page = None
        evidence.append(
            EvidenceItem(
                content=str(raw.get("content") or "").strip(),
                source_file=str(raw.get("source_file") or raw.get("source") or ""),
                source_page=page,
                chunk_id=str(raw.get("chunk_id") or ""),
                content_truncated=bool(raw.get("content_truncated")),
                source_pages=SourceReference(source_pages=raw.get("source_pages") or ()).source_pages,
            )
        )

    total_results = meta.get("total_results", len(raw_results))
    if not isinstance(total_results, int) or isinstance(total_results, bool):
        total_results = len(raw_results)
    total_results = max(total_results, len(raw_results))
    relevant = meta.get("has_relevant_content")
    if relevant is None:
        relevant = data.get("has_relevant_content")
    if relevant is not None:
        relevant = bool(relevant)
    retrieval_hit = bool(meta.get("retrieval_hit") or relevant or total_results)
    error = payload.get("error")
    error_code = (
        str(error.get("code"))
        if isinstance(error, dict) and error.get("code")
        else None
    )
    return RetrievalOutcome(
        ok=payload.get("ok") is True,
        executed=meta.get("executed") is not False,
        query=str(payload.get("query") or ""),
        has_relevant_content=relevant,
        retrieval_hit=retrieval_hit,
        evidence=tuple(evidence),
        total_results=total_results,
        error_code=error_code,
    )


def bound_retrieval_payload(payload: dict[str, Any], max_chars: int) -> str:
    """在工具结果进入 State 前裁剪正文，同时保留引用位置和命中状态。"""
    budget = max(max_chars, 64)
    data = payload.get("data")
    data = data if isinstance(data, dict) else {}
    meta = payload.get("meta")
    meta = meta if isinstance(meta, dict) else {}
    payload["data"] = data
    payload["meta"] = meta
    original = data.get("results")
    original = original if isinstance(original, list) else []
    retrieval_hit = bool(
        original or meta.get("retrieval_hit") or meta.get("has_relevant_content")
    )
    meta.update(
        result_kind=_RETRIEVAL_RESULT_KIND,
        retrieval_hit=retrieval_hit,
        has_relevant_content=False,
        has_visible_content=False,
        total_results=len(original),
        visible_results=0,
        kept_results=0,
        truncated=False,
    )
    data.update(results=[], has_relevant_content=False, has_visible_content=False)

    optional_meta = [
        "timings",
        "matched_query_id",
        "best_similarity",
        "cache_tier",
        "top_score",
        "cache_hit",
        "stage",
        "reranked_count",
        "candidates_count",
        "retrieved_count",
    ]
    bodies: list[str] = []
    for raw in original:
        if not isinstance(raw, dict):
            continue
        body = str(raw.get("content") or "")
        if body.startswith("[来源：") and "\n" in body:
            body = body.split("\n", 1)[1]
        body = body.strip()
        if not body:
            continue
        item = {key: value for key, value in raw.items() if key != "content"}
        if raw.get("supplement_kind") in {"table", "page"}:
            item["content"] = body
            data["results"].append(item)
            meta["visible_results"] = meta["kept_results"] = len(data["results"])
            while _retrieval_json_length(payload) > budget and optional_meta:
                meta.pop(optional_meta.pop(0), None)
            if _retrieval_json_length(payload) > budget:
                if raw.get("supplement_kind") == "page":
                    item.update(content="页面正文因预算未展示；请保持原始锚点和offset，减小max_chars重读。",
                                content_truncated=True, next_offset=raw.get("offset", 0))
                else:
                    item.update(
                        content="表格正文因工具结果预算未展示；请用read_internal_evidence(action=table)，传anchor_chunk_id、block_id及较小行范围继续读取。",
                        content_truncated=True,
                        next_row_start=raw.get("row_start", 0),
                    )
            if _retrieval_json_length(payload) > budget:
                data["results"].pop()
                meta["visible_results"] = meta["kept_results"] = len(data["results"])
                break
            bodies.append(item["content"])
            continue
        minimum = min(len(body), _MIN_VISIBLE_CONTENT_CHARS)
        item.update(content=body[:minimum] + ("…" if len(body) > minimum else ""))
        if len(body) > minimum:
            item["content_truncated"] = True
        data["results"].append(item)
        meta["visible_results"] = meta["kept_results"] = len(data["results"])
        while _retrieval_json_length(payload) > budget and optional_meta:
            meta.pop(optional_meta.pop(0), None)
        for key in ("score", "doc_type", "industry"):
            if _retrieval_json_length(payload) <= budget:
                break
            item.pop(key, None)
        if _retrieval_json_length(payload) > budget:
            data["results"].pop()
            meta["visible_results"] = meta["kept_results"] = len(data["results"])
            break
        bodies.append(body)

    if not bodies and retrieval_hit:
        return _retrieval_budget_error(payload, budget, len(original))

    for index, body in enumerate(bodies):
        item = data["results"][index]
        if item.get("supplement_kind") in {"table", "page"}:
            continue
        remaining_items = len(bodies) - index
        baseline = _retrieval_json_length(payload)
        share = max(0, (budget - baseline) // remaining_items)
        target_length = min(budget, baseline + share)
        current_length = min(len(body), _MIN_VISIBLE_CONTENT_CHARS)
        low, high = current_length, len(body)
        best = current_length
        while low <= high:
            middle = (low + high) // 2
            item["content"] = body[:middle] + ("…" if middle < len(body) else "")
            if middle < len(body):
                item["content_truncated"] = True
            else:
                item.pop("content_truncated", None)
            if _retrieval_json_length(payload) <= target_length:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        item["content"] = body[:best] + ("…" if best < len(body) else "")
        if best < len(body):
            item["content_truncated"] = True
        else:
            item.pop("content_truncated", None)

    visible = bool(data["results"])
    data["has_relevant_content"] = data["has_visible_content"] = visible
    meta["has_relevant_content"] = meta["has_visible_content"] = visible
    meta["truncated"] = len(bodies) < len(original) or any(
        item.get("content_truncated") for item in data["results"]
    )
    encoded = _dump_retrieval(payload)
    if len(encoded) > budget:
        return _retrieval_budget_error(payload, budget, len(original))
    return encoded


def _retrieval_budget_error(
    payload: dict[str, Any], budget: int, total_results: int
) -> str:
    error = {
        "ok": False,
        "tool": payload.get("tool"),
        "query": "",
        "data": None,
        "error": {
            "code": "EVIDENCE_PAYLOAD_TOO_LARGE",
            "message": "检索结果超过输出预算，未向模型提供可引用的正文。",
        },
        "meta": {
            "result_kind": _RETRIEVAL_RESULT_KIND,
            "retrieval_hit": bool(total_results),
            "has_relevant_content": False,
            "has_visible_content": False,
            "total_results": total_results,
            "visible_results": 0,
            "truncated": True,
        },
    }
    if _retrieval_json_length(error) <= budget:
        return _dump_retrieval(error)
    return _dump_retrieval(
        {"ok": False, "error": {"code": "EVIDENCE_PAYLOAD_TOO_LARGE"}}
    )


def _retrieval_json_length(value: dict[str, Any]) -> int:
    return len(_dump_retrieval(value))


def _dump_retrieval(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


_NON_EXECUTED_RAG_ERROR_CODES = frozenset(
    {
        "GRAPH_STEP_BUDGET_EXHAUSTED",
        "INVALID_TOOL_CALL",
        "RAG_CALL_BUDGET_EXHAUSTED",
        "SEARCH_CALL_BUDGET_EXHAUSTED",
        "TOTAL_TOOL_CALL_BUDGET_EXHAUSTED",
        "DUPLICATE_TOOL_QUERY",
        "TOOL_SOFT_BUDGET_EXTENSION_DENIED",
        "TOOL_FAILURE_CIRCUIT_OPEN",
        "TOOL_BUDGET_EXHAUSTED",
        "TOOL_DISABLED",
    }
)


# 工具结果裁剪


@dataclass(frozen=True)
class ToolBatch:
    """工具批次的状态与观测投影。"""

    runs: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    error_count: int
    last_ok_result: dict[str, Any] | None
    consecutive_rag_misses: int


def bound_tool_payload(content: str, max_chars: int) -> str:
    """按工具结果信封结构裁剪正文，同时保留状态、错误和溯源元数据。"""
    floor = max(max_chars, 64)
    try:
        payload = decode_tool_result(content)
    except Exception:
        return _trim_text(content, floor)

    meta = payload.setdefault("meta", {})
    if not isinstance(meta, dict):
        meta = payload["meta"] = {}

    if payload.get("ok") is False or payload.get("data") is None:
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            if len(error["message"]) > floor:
                error["message"] = _trim_text(error["message"], floor)
                meta["truncated"] = True
        return json.dumps(payload, ensure_ascii=False)

    data = payload.get("data")
    if not isinstance(data, dict):
        return json.dumps(payload, ensure_ascii=False)
    if meta.get("result_kind")=="evidence_catalog":
        original=data.get("items",[])
        kept=[]
        used=0
        for item in original if isinstance(original,list) else []:
            size=len(json.dumps(item,ensure_ascii=False))
            if used+size>max_chars:
                break
            kept.append(item)
            used+=size
        data["items"]=kept
        meta.update(total_items=len(original),visible_items=len(kept),truncated=len(kept)<len(original))
        if meta["truncated"]:
            data["note"]="页内目录因预算截断；未显示不代表不存在，不得猜测未显示的图表。"
        return json.dumps(payload,ensure_ascii=False)
    if is_retrieval_payload(payload):
        return bound_retrieval_payload(payload, max_chars)
    results = data.get("results")
    if isinstance(results, list) and results:
        kept: list[Any] = []
        used = 0
        for item in results:
            serialized = json.dumps(item, ensure_ascii=False)
            if used + len(serialized) > max_chars:
                break
            kept.append(item)
            used += len(serialized)
        if len(kept) < len(results):
            data["results"] = kept
            meta.update(
                truncated=True,
                kept_results=len(kept),
                total_results=len(results),
            )
        else:
            meta.setdefault("truncated", False)
    return json.dumps(payload, ensure_ascii=False)


def _trim_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


# 动态工具执行


def bound_tool_messages(messages: list[Any], max_chars: int) -> list[Any]:
    """约束 ToolMessage 正文大小，保留非工具消息原样。"""
    result: list[Any] = []
    for message in messages:
        if isinstance(message, ToolMessage) and isinstance(
            getattr(message, "content", None), str
        ):
            message = message.model_copy(
                update={"content": bound_tool_payload(message.content, max_chars)}
            )
        result.append(message)
    return result


def _validated_tool_messages(
    assistant_message: AIMessage,
    messages: list[Any],
    *,
    max_chars: int,
) -> list[ToolMessage]:
    """在结果进入 State 前统一限幅、补齐并校验工具批次。"""
    bounded = bound_tool_messages(messages, max_chars)
    return repair_and_validate_tool_results(assistant_message, bounded)


async def execute_dynamic_tools(
    state: State,
    config: RunnableConfig,
    dependencies: AgentDependencies,
) -> dict[str, Any]:
    """先执行显式范围检查，再复用工具预算、并发与协议处理。"""
    from knowledge.contracts import DocumentScope, KnowledgeValidationError
    from react_agent.agent.tool_flow.scope_guard import constrain_call

    last = state.messages[-1] if state.messages else None
    if state.retrieval_scope is None or not isinstance(last, AIMessage) or not last.tool_calls:
        return await _execute_dynamic_tools(state, config, dependencies)
    _, active_names = dependencies.active_tools()
    effective, blocked = [], []
    for call in last.tool_calls:
        if call["name"] not in active_names or call["name"] not in dependencies.knowledge_tool_names():
            effective.append(call)
            continue
        try:
            bound = DocumentScope(**state.retrieval_scope)
            effective.append(await constrain_call(call, bound, dependencies))
        except (KnowledgeValidationError, TypeError, ValueError) as exc:
            blocked.append((call, "SCOPE_VIOLATION", str(exc), {"executed": False, "scope": state.retrieval_scope}))
        except Exception:
            logger.exception("scope_anchor_check_failed")
            blocked.append((call, "SCOPE_CHECK_FAILED", "无法核实来源范围，请改用文档和页码定位", {"executed": False}))
    normalized = last.model_copy(update={"tool_calls": effective})
    result = await _execute_dynamic_tools(
        replace(state, messages=[*state.messages[:-1], normalized]), config, dependencies,
    )
    # 用同一消息 ID 更新已注入的有效参数，供后续去重和审计使用。
    effective_by_id = {call["id"]: call for call in effective}
    complete = last.model_copy(update={
        "tool_calls": [effective_by_id.get(call["id"], call) for call in last.tool_calls],
    })
    result["messages"] = [complete, *_validated_tool_messages(
        complete, result.get("messages", []) + _tool_budget_messages(blocked),
        max_chars=dependencies.config.max_tool_output_chars,
    )]
    return result


async def _execute_dynamic_tools(
    state: State,
    config: RunnableConfig,
    dependencies: AgentDependencies,
) -> dict[str, Any]:
    """只执行当前配置允许的工具，并为所有调用生成协议应答。"""
    agent_config = dependencies.config
    active_tools, active_names = dependencies.active_tools()
    retrieval_tool_names = dependencies.tool_names_for(
        ToolCapability.KNOWLEDGE_RETRIEVAL
    )
    knowledge_tool_names = dependencies.knowledge_tool_names()
    search_tool_names = dependencies.tool_names_for(ToolCapability.WEB_SEARCH)
    try:
        last_message = state.messages[-1] if state.messages else None
        invalid_messages = _invalid_tool_messages(last_message)
        if (
            isinstance(last_message, AIMessage)
            and getattr(last_message, "invalid_tool_calls", None)
            and not last_message.tool_calls
        ):
            logger.warning(
                "检测到 %d 条 invalid_tool_calls，已生成错误 ToolMessage",
                len(invalid_messages),
            )
            return {
                "messages": _validated_tool_messages(
                    last_message,
                    invalid_messages,
                    max_chars=agent_config.max_tool_output_chars,
                )
            }

        disabled_calls, executable_calls = _partition_tool_calls(
            last_message,
            active_names,
        )
        current_messages = list(state.messages)
        attempted_rag_calls = count_attempted_tool_calls_in_current_turn(
            current_messages, tool_names=retrieval_tool_names
        )
        attempted_search_calls = count_attempted_tool_calls_in_current_turn(
            current_messages, tool_names=search_tool_names
        )
        attempted_total_calls = count_attempted_tool_calls_in_current_turn(
            current_messages
        )
        allowed_calls, budget_blocked_calls = _apply_tool_call_budgets(
            executable_calls,
            messages=current_messages,
            attempted_rag=attempted_rag_calls,
            attempted_search=attempted_search_calls,
            attempted_total=attempted_total_calls,
            config=agent_config,
            retrieval_tool_names=retrieval_tool_names,
            search_tool_names=search_tool_names,
        )
        if not disabled_calls and not budget_blocked_calls:
            result = await _execute_tool_calls(
                state,
                config,
                active_tools=active_tools,
                calls=allowed_calls,
                retrieval_tool_names=knowledge_tool_names,
                search_tool_names=search_tool_names,
                rag_max_parallel=agent_config.rag_max_parallel,
                search_max_parallel=agent_config.search_max_parallel,
            )
            all_messages = invalid_messages + result.get("messages", [])
            result["messages"] = _validated_tool_messages(
                last_message,
                all_messages,
                max_chars=agent_config.max_tool_output_chars,
            )
            return result

        blocked_messages = _blocked_tool_messages(disabled_calls, active_names)
        budget_messages = _tool_budget_messages(
            budget_blocked_calls,
        )
        executed_messages: list[Any] = []
        if allowed_calls and isinstance(last_message, AIMessage):
            invoke_result = await _execute_tool_calls(
                state,
                config,
                active_tools=active_tools,
                calls=allowed_calls,
                retrieval_tool_names=knowledge_tool_names,
                search_tool_names=search_tool_names,
                rag_max_parallel=agent_config.rag_max_parallel,
                search_max_parallel=agent_config.search_max_parallel,
            )
            executed_messages = invoke_result.get("messages", [])

        update: dict[str, Any] = {
            "messages": _validated_tool_messages(
                last_message,
                invalid_messages
                + blocked_messages
                + budget_messages
                + executed_messages,
                max_chars=agent_config.max_tool_output_chars,
            )
        }
        terminal_codes = [item[1] for item in budget_blocked_calls]
        if "TOTAL_TOOL_CALL_BUDGET_EXHAUSTED" in terminal_codes:
            update["termination_reason"] = TerminationReason.TOTAL_TOOL_CALL_BUDGET_EXHAUSTED.value
        elif "RAG_CALL_BUDGET_EXHAUSTED" in terminal_codes:
            update["termination_reason"] = TerminationReason.RAG_CALL_BUDGET_EXHAUSTED.value
        elif "SEARCH_CALL_BUDGET_EXHAUSTED" in terminal_codes:
            update["termination_reason"] = TerminationReason.SEARCH_CALL_BUDGET_EXHAUSTED.value
        elif "TOOL_FAILURE_CIRCUIT_OPEN" in terminal_codes:
            update["termination_reason"] = TerminationReason.TOOL_FAILURE_CIRCUIT_OPEN.value
        return update
    except Exception as exc:
        return _recover_from_execution_error(state, dependencies, exc)


def _invalid_tool_messages(last_message: Any) -> list[ToolMessage]:
    if not isinstance(last_message, AIMessage):
        return []
    result: list[ToolMessage] = []
    for invalid_call in getattr(last_message, "invalid_tool_calls", None) or []:
        call_id = invalid_call.get("id") or ""
        name = invalid_call.get("name") or "unknown"
        error = invalid_call.get("error") or "参数 JSON 解析失败"
        args = invalid_call.get("args") or ""
        result.append(
            ToolMessage(
                tool_call_id=call_id,
                name=name,
                content=json.dumps(
                    tool_error(
                        tool_name=name,
                        query=str(args)[:200],
                        code="INVALID_TOOL_CALL",
                        message=(
                            f"工具参数 JSON 解析失败：{str(error)[:300]}。"
                            "请检查参数格式后重新调用。"
                        ),
                        meta={"executed": False},
                    ),
                    ensure_ascii=False,
                ),
            )
        )
    return result


def _partition_tool_calls(
    last_message: Any,
    active_names: frozenset[str],
) -> tuple[list[Any], list[Any]]:
    blocked: list[Any] = []
    allowed: list[Any] = []
    if not isinstance(last_message, AIMessage):
        return blocked, allowed
    for tool_call in last_message.tool_calls or []:
        name = get_tool_call_name(tool_call)
        if name and name not in active_names:
            blocked.append(tool_call)
        else:
            allowed.append(tool_call)
    return blocked, allowed


def _tool_call_waves(
    calls: list[Any],
    *,
    retrieval_tool_names: frozenset[str],
    search_tool_names: frozenset[str],
    rag_max_parallel: int,
    search_max_parallel: int,
) -> list[list[Any]]:
    """按能力并发上限把同一模型批次拆成顺序执行波次。"""
    pending = list(calls)
    waves: list[list[Any]] = []
    while pending:
        wave: list[Any] = []
        deferred: list[Any] = []
        rag_count = search_count = 0
        for call in pending:
            name = get_tool_call_name(call) or ""
            if name in retrieval_tool_names and rag_count >= rag_max_parallel:
                deferred.append(call)
                continue
            if name in search_tool_names and search_count >= search_max_parallel:
                deferred.append(call)
                continue
            wave.append(call)
            rag_count += int(name in retrieval_tool_names)
            search_count += int(name in search_tool_names)
        waves.append(wave)
        pending = deferred
    return waves


async def _execute_tool_calls(
    state: State,
    config: RunnableConfig,
    *,
    active_tools: tuple[Any, ...],
    calls: list[Any],
    retrieval_tool_names: frozenset[str],
    search_tool_names: frozenset[str],
    rag_max_parallel: int,
    search_max_parallel: int,
) -> dict[str, Any]:
    """通过多个 ToolNode 波次执行，保持每个调用仍只产生一个 ToolMessage。"""
    if not calls:
        return {"messages": []}
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        return {"messages": []}
    node = ToolNode(active_tools, handle_tool_errors=True)
    combined_result: dict[str, Any] = {"messages": []}
    for wave in _tool_call_waves(
        calls,
        retrieval_tool_names=retrieval_tool_names,
        search_tool_names=search_tool_names,
        rag_max_parallel=rag_max_parallel,
        search_max_parallel=search_max_parallel,
    ):
        filtered_message = last_message.model_copy(update={"tool_calls": wave})
        transient_messages = list(state.messages[:-1]) + [filtered_message]
        transient_state = replace(state, messages=transient_messages)
        invoke_result = await node.ainvoke(transient_state, config)
        for key, value in invoke_result.items():
            if key == "messages":
                combined_result["messages"].extend(value or [])
            elif isinstance(value, list) and isinstance(combined_result.get(key), list):
                combined_result[key].extend(value)
            else:
                combined_result[key] = value
    return combined_result


def _normalized_query(tool_call: Any) -> str:
    args = tool_call.get("args", {}) if isinstance(tool_call, dict) else {}
    scope_keys = ("source_file", "document_id", "page_start", "page_end", "strict_pages")
    scope_values = [args.get(key) for key in scope_keys] if isinstance(args, dict) else []
    has_scope = any(value is not None for value in scope_values[:4]) or (
        isinstance(args, dict) and bool(args.get("strict_pages"))
    )
    if scope_values:
        scope_values[-1] = args.get("strict_pages", False)
        if scope_values[2] is not None and scope_values[3] is None:
            scope_values[3] = scope_values[2]
    if isinstance(args,dict) and (args.get("anchor_chunk_id") is not None or tool_call.get("name") == "read_internal_evidence"):
        return "evidence_read:"+json.dumps([args.get("anchor_chunk_id"),args.get("action","list"),
            args.get("block_id"),args.get("query",""),args.get("row_query",""),
            args.get("row_start",0),args.get("row_end"),args.get("offset",0),args.get("max_chars",2000),
            *scope_values],ensure_ascii=True,separators=(",",":"))
    query = " ".join(_tool_query(tool_call).casefold().split())
    return query + ":scope:" + json.dumps(scope_values, ensure_ascii=True) if has_scope else query


def _previous_tool_queries(messages: list[AnyMessage]) -> set[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    last_human_index = find_last_real_human_index(messages)
    calls = {}
    for message in messages[max(0, last_human_index) :]:
        if isinstance(message, AIMessage):
            calls.update({call.get("id"): call for call in message.tool_calls})
        if not isinstance(message, ToolMessage):
            continue
        payload = _try_decode(message)
        meta = payload.get("meta") if payload else None
        if isinstance(meta, dict) and meta.get("executed") is False:
            continue
        query = str(payload.get("query") or "") if payload else ""
        normalized = " ".join(query.casefold().split())
        call = calls.get(message.tool_call_id)
        if call and isinstance(call.get("args"), dict):
            normalized = _normalized_query(call)
        if normalized:
            seen.add((getattr(message, "name", "") or "", normalized))
    return seen


def _consecutive_tool_failures(
    messages: list[AnyMessage], tool_names: frozenset[str]
) -> int:
    failures = 0
    for message in reversed(_current_turn_tool_messages(messages, tool_names)):
        payload = _try_decode(message)
        meta = payload.get("meta") if payload else None
        if isinstance(meta, dict) and meta.get("executed") is False:
            continue
        if payload is None or payload.get("ok") is False:
            failures += 1
            continue
        break
    return failures


def _apply_tool_call_budgets(
    calls: list[Any],
    *,
    messages: list[AnyMessage],
    attempted_rag: int,
    attempted_search: int,
    attempted_total: int,
    config: Any,
    retrieval_tool_names: frozenset[str],
    search_tool_names: frozenset[str],
) -> tuple[list[Any], list[tuple[Any, str, str, dict[str, Any]]]]:
    """统一应用重复、软扩展、熔断及三类硬预算。"""
    allowed: list[Any] = []
    blocked: list[tuple[Any, str, str, dict[str, Any]]] = []
    seen_queries = _previous_tool_queries(messages)
    rag_failures = _consecutive_tool_failures(messages, retrieval_tool_names)
    search_failures = _consecutive_tool_failures(messages, search_tool_names)
    for tool_call in calls:
        name = get_tool_call_name(tool_call) or "unknown"
        is_rag = name in retrieval_tool_names
        is_search = name in search_tool_names
        normalized = _normalized_query(tool_call)
        meta = {"executed": False}
        if normalized and (name, normalized) in seen_queries:
            blocked.append((tool_call, "DUPLICATE_TOOL_QUERY", "本轮已执行过相同查询，该调用未执行。", meta))
            continue
        if attempted_total >= config.total_tool_call_limit:
            meta.update(attempted=attempted_total, limit=config.total_tool_call_limit)
            blocked.append((tool_call, "TOTAL_TOOL_CALL_BUDGET_EXHAUSTED", "本轮工具调用总次数已达到上限，该调用未执行。", meta))
            continue
        if is_rag and attempted_rag >= config.rag_call_limit:
            meta.update(attempted=attempted_rag, limit=config.rag_call_limit)
            blocked.append((tool_call, "RAG_CALL_BUDGET_EXHAUSTED", "本轮知识库检索次数已达到上限，该调用未执行。", meta))
            continue
        if is_search and attempted_search >= config.search_call_limit:
            meta.update(attempted=attempted_search, limit=config.search_call_limit)
            blocked.append((tool_call, "SEARCH_CALL_BUDGET_EXHAUSTED", "本轮联网搜索次数已达到上限，该调用未执行。", meta))
            continue
        failures = rag_failures if is_rag else search_failures if is_search else 0
        if failures >= config.consecutive_failure_threshold:
            meta.update(consecutive_failures=failures)
            blocked.append((tool_call, "TOOL_FAILURE_CIRCUIT_OPEN", "同类工具连续失败，熔断器已开启，该调用未执行。", meta))
            continue
        soft_limit = config.rag_soft_call_limit if is_rag else config.search_soft_call_limit if is_search else None
        attempted_kind = attempted_rag if is_rag else attempted_search
        if soft_limit is not None and attempted_kind >= soft_limit and not normalized:
            meta.update(attempted=attempted_kind, soft_limit=soft_limit)
            blocked.append((tool_call, "TOOL_SOFT_BUDGET_EXTENSION_DENIED", "普通额度已用尽；扩展额度要求提供非空且未重复的新查询。", meta))
            continue
        if soft_limit is not None and attempted_kind >= soft_limit:
            meta["extended_budget"] = True
            logger.info(
                "tool_extended_budget_accepted | tool=%s attempted=%s soft_limit=%s",
                name,
                attempted_kind,
                soft_limit,
            )
        allowed.append(tool_call)
        attempted_total += 1
        if is_rag:
            attempted_rag += 1
        if is_search:
            attempted_search += 1
        if normalized:
            seen_queries.add((name, normalized))
    return allowed, blocked


def _tool_query(tool_call: Any) -> str:
    args = tool_call.get("args", {}) if isinstance(tool_call, dict) else {}
    if isinstance(args, dict):
        return str(args.get("query") or "")[:200]
    return str(args)[:200]


def _tool_budget_messages(
    blocked_calls: list[tuple[Any, str, str, dict[str, Any]]],
) -> list[ToolMessage]:
    return [
        ToolMessage(
            tool_call_id=tool_call.get("id", ""),
            name=get_tool_call_name(tool_call) or "unknown",
            content=json.dumps(
                tool_error(
                    tool_name=get_tool_call_name(tool_call) or "unknown",
                    query=_tool_query(tool_call),
                    code=code,
                    message=message,
                    meta=meta,
                ),
                ensure_ascii=False,
            ),
        )
        for tool_call, code, message, meta in blocked_calls
    ]


def _blocked_tool_messages(
    blocked_calls: list[Any],
    active_names: frozenset[str],
) -> list[ToolMessage]:
    return [
        ToolMessage(
            tool_call_id=tool_call.get("id", ""),
            name=get_tool_call_name(tool_call) or "unknown",
            content=json.dumps(
                tool_error(
                    tool_name=get_tool_call_name(tool_call) or "unknown",
                    query=str(tool_call.get("args", "")),
                    code="TOOL_DISABLED",
                    message=(
                        f"工具 '{get_tool_call_name(tool_call)}' 在当前配置下已被禁用。"
                        f"可用工具：{sorted(active_names)}。"
                    ),
                    meta={"executed": False},
                ),
                ensure_ascii=False,
            ),
        )
        for tool_call in blocked_calls
    ]


def _recover_from_execution_error(
    state: State,
    dependencies: AgentDependencies,
    exc: Exception,
) -> dict[str, Any]:
    logger.error(
        "工具执行层未预期异常：%s: %s",
        type(exc).__name__,
        exc,
        exc_info=True,
    )
    target_index = -1
    required_ids: list[str] = []
    for index in range(len(state.messages) - 1, -1, -1):
        call_ids = extract_tool_call_ids(state.messages[index])
        if call_ids:
            target_index = index
            required_ids = call_ids
            break

    if target_index < 0:
        raise exc

    answered_ids = {
        message.tool_call_id
        for message in state.messages[target_index + 1 :]
        if isinstance(message, ToolMessage)
    }
    missing = [
        ToolMessage(
            tool_call_id=tool_call_id,
            name="unknown",
            content=json.dumps(
                tool_error(
                    tool_name="unknown",
                    query="",
                    code="TOOL_NODE_CRASH",
                    message=f"工具执行层异常：{type(exc).__name__}: {exc}",
                ),
                ensure_ascii=False,
            ),
        )
        for tool_call_id in required_ids
        if tool_call_id not in answered_ids
    ]
    if not missing:
        raise exc

    logger.error("工具执行异常后补齐 %d 条 ToolMessage", len(missing))
    assistant_message = state.messages[target_index]
    if not isinstance(assistant_message, AIMessage):
        raise exc
    return {
        "messages": _validated_tool_messages(
            assistant_message,
            missing,
            max_chars=dependencies.config.max_tool_output_chars,
        )
    }


# 工具批次统计


def _current_turn_rag_messages(
    messages: list[AnyMessage],
    retrieval_tool_names: frozenset[str],
) -> list[ToolMessage]:
    last_human_index = find_last_real_human_index(messages)
    if last_human_index < 0:
        return []
    return [
        message
        for message in messages[last_human_index:]
        if isinstance(message, ToolMessage)
        and getattr(message, "name", None) in retrieval_tool_names
    ]


def _current_turn_tool_messages(
    messages: list[AnyMessage], tool_names: frozenset[str] | None = None
) -> list[ToolMessage]:
    last_human_index = find_last_real_human_index(messages)
    if last_human_index < 0:
        return []
    return [
        message
        for message in messages[last_human_index:]
        if isinstance(message, ToolMessage)
        and (tool_names is None or getattr(message, "name", None) in tool_names)
    ]


def _try_decode(message: ToolMessage) -> dict[str, Any] | None:
    try:
        return decode_tool_result(getattr(message, "content", None))
    except (TypeError, ValueError):
        return None


def count_attempted_rag_calls_in_current_turn(
    messages: list[AnyMessage],
    *,
    retrieval_tool_names: frozenset[str],
) -> int:
    """统计当前用户轮次中实际接受执行的 RAG 调用次数。"""
    count = 0
    for message in _current_turn_rag_messages(messages, retrieval_tool_names):
        payload = _try_decode(message)
        if payload is None:
            count += 1
            continue

        meta = payload.get("meta")
        if isinstance(meta, dict) and meta.get("executed") is False:
            continue
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if code in _NON_EXECUTED_RAG_ERROR_CODES:
            continue
        count += 1
    return count


def count_attempted_tool_calls_in_current_turn(
    messages: list[AnyMessage],
    *,
    tool_names: frozenset[str] | None = None,
) -> int:
    """统计当前用户轮次中实际执行的指定能力或全部工具调用。"""
    count = 0
    for message in _current_turn_tool_messages(messages, tool_names):
        payload = _try_decode(message)
        if payload is None:
            count += 1
            continue
        meta = payload.get("meta")
        if isinstance(meta, dict) and meta.get("executed") is False:
            continue
        count += 1
    return count


def count_successful_rag_calls_in_current_turn(
    messages: list[AnyMessage],
    *,
    retrieval_tool_names: frozenset[str],
) -> int:
    """统计当前用户轮次中成功完成的私有知识库检索次数。"""
    count = 0
    for message in _current_turn_rag_messages(messages, retrieval_tool_names):
        payload = _try_decode(message)
        if payload is not None and payload.get("ok") is True:
            count += 1
    return count


def parse_tool_batch(
    messages: list[AnyMessage],
    *,
    timezone: str,
    retrieval_tool_names: frozenset[str],
) -> ToolBatch | None:
    """解析消息尾部工具结果，并计算当前轮连续 RAG 未命中次数。"""
    tool_messages = extract_recent_tool_messages(messages)
    if not tool_messages:
        return None

    runs: list[dict[str, Any]] = []
    last_ok_result: dict[str, Any] | None = None
    for tool_message in tool_messages:
        try:
            payload = decode_tool_result(getattr(tool_message, "content", None))
        except Exception as exc:
            payload = {}
            run_ok: bool | None = False
            run_error: Any = {
                "code": "PARSE_FAILED",
                "message": f"{type(exc).__name__}: {exc}",
            }
        else:
            raw_ok = payload.get("ok")
            run_ok = bool(raw_ok) if raw_ok is not None else None
            run_error = payload.get("error")

        meta = payload.get("meta")
        executed = not (isinstance(meta, dict) and meta.get("executed") is False)

        run = {
            "tool": getattr(tool_message, "name", "") or "unknown_tool",
            "query": payload.get("query"),
            "executed": executed,
            "ok": run_ok,
            "error": run_error,
            "meta": meta,
            "sources": _source_summaries(payload),
            "ts": now_iso_in_timezone(timezone),
        }
        if payload.get("ok") is True:
            last_ok_result = payload
        runs.append(run)

    errors = [run for run in runs if run.get("ok") is False]
    return ToolBatch(
        runs=runs,
        errors=errors,
        error_count=len(errors),
        last_ok_result=last_ok_result,
        consecutive_rag_misses=_count_consecutive_rag_misses(
            messages,
            retrieval_tool_names,
        ),
    )


def _source_summaries(
    payload: dict[str, Any], *, limit: int = 12
) -> list[dict[str, Any]]:
    """为观测面板提取有界来源位置，不复制工具正文。"""
    try:
        outcome = decode_retrieval_outcome(payload)
    except (TypeError, ValueError):
        return []
    if outcome is None:
        return []
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, Any, str]] = set()
    for item in outcome.evidence:
        source = item.source_file
        page = item.source_page
        chunk_id = item.chunk_id
        if not source and page is None and not chunk_id:
            continue
        key = (source, page, chunk_id)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "source_file": source or None,
                "source_page": page,
                "chunk_id": chunk_id or None,
                **({"source_pages": list(item.source_pages)} if item.source_pages else {}),
            }
        )
        if len(sources) >= limit:
            break
    return sources


def _count_consecutive_rag_misses(
    messages: list[AnyMessage],
    retrieval_tool_names: frozenset[str],
) -> int:
    results: list[bool] = []
    for message in _current_turn_rag_messages(messages, retrieval_tool_names):
        try:
            outcome = decode_retrieval_outcome(getattr(message, "content", None))
        except (TypeError, ValueError):
            continue
        if outcome is None or not outcome.ok:
            continue
        has_content = outcome.has_relevant_content
        if has_content is not None:
            results.append(bool(has_content))

    consecutive_misses = 0
    for has_content in reversed(results):
        if has_content:
            break
        consecutive_misses += 1
    return consecutive_misses


__all__ = [
    "EvidenceItem",
    "RetrievalOutcome",
    "ToolBatch",
    "bound_retrieval_payload",
    "bound_tool_messages",
    "bound_tool_payload",
    "count_attempted_rag_calls_in_current_turn",
    "count_attempted_tool_calls_in_current_turn",
    "count_successful_rag_calls_in_current_turn",
    "decode_retrieval_outcome",
    "execute_dynamic_tools",
    "is_retrieval_payload",
    "parse_tool_batch",
]
