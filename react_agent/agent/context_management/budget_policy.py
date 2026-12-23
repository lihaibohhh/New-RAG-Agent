"""为一次模型调用选择可放入上下文窗口的完整消息。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from react_agent.agent.context_management.budgeting import (
    MessageTokenCounter,
    estimate_tool_schema_tokens,
    trim_history_to_budget,
)
from react_agent.agent.context_management.contracts import (
    BudgetReport,
    ContextBudget,
    ContextBudgetExceeded,
    HistoricalTurnReference,
)
from react_agent.agent.context_management.evidence import (
    attach_evidence_index,
    render_evidence_index,
    render_historical_evidence_index,
    select_historical_evidence,
)
from react_agent.agent.context_management.projection import (
    project_completed_tool_messages,
    project_current_tool_messages,
    project_historical_turns,
    resolve_historical_turn_memories,
    project_historical_references,
    historical_reference_message,
)
from react_agent.agent.context_management.segmentation import (
    collapse_consecutive_humans,
    segment_current_turn,
    segment_turn_blocks,
)


@dataclass(frozen=True)
class ContextSelection:
    """上下文策略选出的模型可见消息与诊断摘要。"""

    messages: list[Any]
    historical_evidence_text: str
    historical_evidence_omitted_by_budget: int
    historical_references: tuple[HistoricalTurnReference, ...]
    budget_report: BudgetReport | None
    completed_message_count: int
    current_turn_message_count: int
    history_truncated: bool
    historical_turn_levels: tuple[tuple[str, str], ...]


_HISTORY_LEVELS = ("L0", "L1", "L2", "L3")


def _advance_oldest_turn_level(
    levels: dict[str, str],
    *,
    summaries: dict[str, bool],
    recent_rich_turns: int = 4,
) -> bool:
    """优先逐级降低较早轮次，最近四轮最后处理。"""
    turn_ids = list(levels)
    split = max(0, len(turn_ids) - max(0, recent_rich_turns))
    preferred = [*turn_ids[:split], *turn_ids[split:]]
    for turn_id in preferred:
        current = levels[turn_id]
        if current == "L3":
            continue
        next_index = _HISTORY_LEVELS.index(current) + 1
        next_level = _HISTORY_LEVELS[next_index]
        if next_level == "L2" and not summaries.get(turn_id, False):
            next_level = "L3"
        levels[turn_id] = next_level
        return True
    return False


def _historical_evidence_tokens(
    memories: list[Any],
    levels: dict[str, str],
    counter: MessageTokenCounter,
) -> int:
    """估算逐轮投影中真正保留的历史证据正文。"""
    excerpts: list[dict[str, str]] = []
    for memory in memories:
        level = levels.get(memory.turn_id, memory.compression_level)
        if level == "L3":
            continue
        evidence = list(memory.evidence)
        if level == "L2":
            evidence = evidence[:1]
        for item in evidence:
            limit = None
            if level == "L1":
                limit = 160 if item.kind == "web_search" else 240
            elif level == "L2":
                limit = 120
            excerpt = item.exact_excerpt if limit is None else item.exact_excerpt[:limit]
            if excerpt:
                excerpts.append({"content": excerpt})
    return counter.count(excerpts)


def _drop_oldest_completed_turn(messages: list[Any]) -> list[Any] | None:
    """只移除已完成历史的最早一轮，绝不删除当前用户轮次。"""
    segments = segment_current_turn(messages)
    completed = list(segments.completed)
    if not completed:
        return None
    blocks = segment_turn_blocks(completed)
    return [message for block in blocks[1:] for message in block] + list(
        segments.current
    )


def _budget_report(
    selected: list[Any],
    projected: list[Any],
    *,
    counter: MessageTokenCounter,
    budget: ContextBudget,
    system_tokens: int,
    directive_tokens: int,
    tool_schema_tokens: int,
    evidence_tokens: int,
    historical_evidence_tokens: int,
    original_completed_count: int,
    projected_tool_message_count: int = 0,
    tool_content_chars_removed: int = 0,
    evidence_excerpt_chars_removed: int = 0,
    evidence_records_omitted_by_budget: int = 0,
    historical_turn_levels: tuple[tuple[str, str], ...] = (),
) -> BudgetReport:
    segments = segment_current_turn(projected)
    current = list(segments.current)
    recent_history_tokens = counter.count(list(segments.completed))
    current_user_tokens = counter.count(current[:1])
    current_turn_other_tokens = counter.count(current[1:])
    estimated_input_tokens = (
        system_tokens
        + directive_tokens
        + tool_schema_tokens
        + historical_evidence_tokens
        + recent_history_tokens
        + current_user_tokens
        + current_turn_other_tokens
    )
    projection_reasons = tuple(
        reason
        for applied, reason in (
            (tool_content_chars_removed > 0, "tool_payload_budget"),
            (evidence_excerpt_chars_removed > 0, "evidence_excerpt_budget"),
            (evidence_records_omitted_by_budget > 0, "evidence_record_budget"),
            (
                any(level == "L1" for _, level in historical_turn_levels),
                "history_level_l1",
            ),
            (
                any(level == "L2" for _, level in historical_turn_levels),
                "history_level_l2",
            ),
            (
                any(level == "L3" for _, level in historical_turn_levels),
                "history_level_l3",
            ),
        )
        if applied
    )
    return BudgetReport(
        input_limit_tokens=budget.input_limit_tokens,
        input_target_tokens=budget.input_target_tokens,
        estimated_input_tokens=estimated_input_tokens,
        system_tokens=system_tokens,
        directive_tokens=directive_tokens,
        tool_schema_tokens=tool_schema_tokens,
        current_user_tokens=current_user_tokens,
        current_turn_other_tokens=current_turn_other_tokens,
        evidence_tokens=evidence_tokens + historical_evidence_tokens,
        recent_history_tokens=recent_history_tokens,
        historical_evidence_tokens=historical_evidence_tokens,
        reserved_completion_tokens=budget.reserved_completion_tokens,
        safety_margin_tokens=budget.safety_margin_tokens,
        context_window_tokens=budget.context_window_tokens,
        dropped_completed_message_count=max(
            0,
            original_completed_count - len(segment_current_turn(selected).completed),
        ),
        projected_tool_message_count=projected_tool_message_count,
        tool_content_chars_removed=tool_content_chars_removed,
        evidence_excerpt_chars_removed=evidence_excerpt_chars_removed,
        evidence_records_omitted_by_budget=evidence_records_omitted_by_budget,
        projection_reasons=projection_reasons,
        historical_turn_levels=historical_turn_levels,
        token_estimate_multiplier=budget.token_estimate_multiplier,
        soft_target_exceeded=estimated_input_tokens > budget.input_target_tokens,
    )


def _projected_candidates(
    messages: list[Any],
    records: list[dict[str, Any]],
    omitted_count: int,
):
    """先缩减重复证据摘录，再缩减工具正文，最后缩减索引条数。"""
    original_excerpt_chars = sum(len(str(record.get("excerpt", ""))) for record in records)
    specs = [(None, excerpt_chars, None) for excerpt_chars in (120, 60, 0)]
    specs.extend((tool_chars, 0, None) for tool_chars in (2048, 1024, 512, 256, 0))
    specs.extend((0, 0, count) for count in (12, 8, 4, 2, 1, 0))
    for tool_chars, excerpt_chars, max_records in specs:
        if tool_chars is None:
            base = messages
            projected_count = removed_chars = 0
        else:
            base, projected_count, removed_chars = project_current_tool_messages(
                messages, max_chars=tool_chars
            )
        visible_records = records if max_records is None else records[:max_records]
        visible_excerpt_chars = sum(
            len(str(record.get("excerpt", ""))[:excerpt_chars])
            for record in visible_records
        )
        index = render_evidence_index(
            records,
            omitted_count=omitted_count,
            max_records=max_records,
            max_excerpt_chars=excerpt_chars,
        )
        yield (
            base,
            attach_evidence_index(base, index),
            projected_count,
            removed_chars,
            original_excerpt_chars - visible_excerpt_chars,
            len(records) - len(visible_records),
        )


def select_context_messages(
    messages: list[Any],
    *,
    config: Any,
    counter: MessageTokenCounter,
    budget: ContextBudget | None,
    system_prompt: str,
    directive: str | None,
    bound_tools: tuple[Any, ...],
    turn_evidence: list[dict[str, Any]],
    turn_evidence_omitted_count: int,
    conversation_evidence: list[dict[str, Any]],
    conversation_evidence_omitted_count: int,
    historical_source_messages: list[Any] | None = None,
    turn_memories: list[dict[str, Any]] | None = None,
    include_locators: bool = True,
) -> ContextSelection:
    """统一应用历史上限与总输入预算，保持当前轮工具交换完整。"""
    original_segments = segment_current_turn(messages)
    original_completed_count = len(original_segments.completed)
    selected = list(messages)
    history_truncated = False
    source_history = list(historical_source_messages or [])
    resolved_memories = resolve_historical_turn_memories(
        source_history, list(turn_memories or [])
    )
    turn_levels = {
        memory.turn_id: memory.compression_level for memory in resolved_memories
    }
    turn_summaries = {
        memory.turn_id: bool(memory.summary) for memory in resolved_memories
    }
    turn_memory_mode = bool(turn_levels)
    history_floor_exceeded = False
    recent_rich_turns = int(getattr(config, "history_recent_rich_turns", 4))
    history_evidence_tokens = int(
        getattr(config, "history_evidence_tokens", config.max_history_tokens)
    )
    history_rich_tokens = int(
        getattr(config, "history_rich_tokens", config.max_history_tokens)
    )

    def projected_turn_history() -> list[Any]:
        return project_historical_turns(
            source_history,
            list(turn_memories or []),
            level_overrides=turn_levels,
            include_locators=include_locators,
        )

    def reproject_turn_history() -> list[Any]:
        history = projected_turn_history()
        return collapse_consecutive_humans(
            [*history, *list(original_segments.current)]
        )

    def projected_references() -> tuple[HistoricalTurnReference, ...]:
        return project_historical_references(
            source_history, list(turn_memories or []), level_overrides=turn_levels,
        )

    def projected_history_tokens() -> int:
        reference = historical_reference_message(
            projected_references(), include_locators=include_locators,
        )
        return counter.count(projected_turn_history()) + (
            counter.count([reference]) if reference is not None else 0
        )

    if turn_memory_mode:
        selected = reproject_turn_history()
        if config.enable_history_truncation and config.max_history_tokens > 0:
            while _historical_evidence_tokens(
                resolved_memories, turn_levels, counter
            ) > min(history_evidence_tokens, config.max_history_tokens):
                if not _advance_oldest_turn_level(
                    turn_levels,
                    summaries=turn_summaries,
                    recent_rich_turns=recent_rich_turns,
                ):
                    break
                selected = reproject_turn_history()
            while projected_history_tokens() > min(
                history_rich_tokens, config.max_history_tokens
            ):
                if not _advance_oldest_turn_level(
                    turn_levels,
                    summaries=turn_summaries,
                    recent_rich_turns=recent_rich_turns,
                ):
                    break
                selected = reproject_turn_history()
            while projected_history_tokens() > config.max_history_tokens:
                if not _advance_oldest_turn_level(
                    turn_levels,
                    summaries=turn_summaries,
                    recent_rich_turns=recent_rich_turns,
                ):
                    break
                selected = reproject_turn_history()
            history_truncated = any(
                level != "L0" for level in turn_levels.values()
            )
            history_floor_exceeded = (
                projected_history_tokens() > config.max_history_tokens
            )
    elif config.enable_history_truncation and config.max_history_tokens > 0:
        source_tokens = counter.count(selected)
        trimmed = trim_history_to_budget(
            selected,
            max_tokens=config.max_history_tokens,
            token_counter=counter,
        )
        if not trimmed:
            trimmed = list(original_segments.current or selected[-1:])
        selected = collapse_consecutive_humans(trimmed)
        selected_completed = segment_current_turn(selected).completed
        history_truncated = bool(
            source_tokens > config.max_history_tokens
            and len(segment_turn_blocks(original_segments.completed))
            > len(segment_turn_blocks(selected_completed))
        )
    else:
        selected = collapse_consecutive_humans(selected)

    evidence_index = render_evidence_index(
        turn_evidence, omitted_count=turn_evidence_omitted_count
    )
    historical_evidence_limit = len(conversation_evidence)
    historical_evidence_text = ""
    historical_evidence_omitted_by_budget = 0
    budget_report: BudgetReport | None = None
    if budget is not None:
        system_tokens = counter.count([{"role": "system", "content": system_prompt}])
        directive_tokens = (
            counter.count([{"role": "system", "content": directive}])
            if directive
            else 0
        )
        tool_schema_tokens = estimate_tool_schema_tokens(
            bound_tools, token_counter=counter
        )
        active_limit_tokens = budget.input_target_tokens

    while True:
        historical_references = projected_references()
        historical_records = select_historical_evidence(
            conversation_evidence, selected
        )
        if historical_evidence_limit > 0 and historical_records:
            historical_evidence_text = render_historical_evidence_index(
                historical_records,
                omitted_count=conversation_evidence_omitted_count,
                max_records=historical_evidence_limit,
                include_locators=include_locators,
            )
        else:
            historical_evidence_text = ""
        historical_evidence_omitted_by_budget = max(
            0, len(historical_records) - historical_evidence_limit
        )
        projected = attach_evidence_index(selected, evidence_index)
        if budget is None:
            selected = projected
            break

        evidence_tokens = counter.count(projected) - counter.count(selected)
        reference = historical_reference_message(
            historical_references, include_locators=include_locators,
            legacy_text=historical_evidence_text,
        )
        historical_evidence_tokens = counter.count([reference]) if reference is not None else 0
        budget_report = _budget_report(
            selected,
            projected,
            counter=counter,
            budget=budget,
            system_tokens=system_tokens,
            directive_tokens=directive_tokens,
            tool_schema_tokens=tool_schema_tokens,
            evidence_tokens=evidence_tokens,
            historical_evidence_tokens=historical_evidence_tokens,
            original_completed_count=original_completed_count,
            historical_turn_levels=tuple(turn_levels.items()),
        )
        fixed_tokens = system_tokens + directive_tokens + tool_schema_tokens
        if fixed_tokens > budget.input_limit_tokens:
            reason = "FIXED_CONTEXT_TOO_LARGE"
        elif fixed_tokens + budget_report.current_user_tokens > budget.input_limit_tokens:
            reason = "USER_INPUT_TOO_LARGE"
        elif history_floor_exceeded:
            reason = "HISTORY_QUESTIONS_TOO_LARGE"
        elif budget_report.estimated_input_tokens <= active_limit_tokens:
            selected = projected
            break
        else:
            if segment_current_turn(selected).completed:
                if turn_memory_mode and _advance_oldest_turn_level(
                    turn_levels,
                    summaries=turn_summaries,
                    recent_rich_turns=recent_rich_turns,
                ):
                    selected = reproject_turn_history()
                    continue
                for tool_chars in (2048, 1024, 512, 256, 0):
                    old_base, projected_count, removed_chars = (
                        project_completed_tool_messages(
                            selected, max_chars=tool_chars
                        )
                    )
                    if not projected_count:
                        continue
                    old_candidate = attach_evidence_index(old_base, evidence_index)
                    candidate_report = _budget_report(
                        selected,
                        old_candidate,
                        counter=counter,
                        budget=budget,
                        system_tokens=system_tokens,
                        directive_tokens=directive_tokens,
                        tool_schema_tokens=tool_schema_tokens,
                        evidence_tokens=counter.count(old_candidate)
                        - counter.count(old_base),
                        historical_evidence_tokens=historical_evidence_tokens,
                        original_completed_count=original_completed_count,
                        projected_tool_message_count=projected_count,
                        tool_content_chars_removed=removed_chars,
                        historical_turn_levels=tuple(turn_levels.items()),
                    )
                    if candidate_report.estimated_input_tokens <= active_limit_tokens:
                        selected = old_candidate
                        budget_report = candidate_report
                        break
                if budget_report.estimated_input_tokens <= active_limit_tokens:
                    break
            if not turn_memory_mode:
                shorter = _drop_oldest_completed_turn(selected)
                if shorter is not None:
                    selected = shorter
                    continue
            if historical_evidence_limit > 0 and historical_records:
                historical_evidence_limit = (
                    0
                    if historical_evidence_limit == 1
                    else max(1, historical_evidence_limit // 2)
                )
                continue
            for (
                candidate_base,
                candidate,
                projected_count,
                removed_chars,
                excerpt_chars_removed,
                records_omitted,
            ) in _projected_candidates(
                selected, turn_evidence, turn_evidence_omitted_count
            ):
                budget_report = _budget_report(
                    selected,
                    candidate,
                    counter=counter,
                    budget=budget,
                    system_tokens=system_tokens,
                    directive_tokens=directive_tokens,
                    tool_schema_tokens=tool_schema_tokens,
                    evidence_tokens=counter.count(candidate)
                    - counter.count(candidate_base),
                    historical_evidence_tokens=historical_evidence_tokens,
                    original_completed_count=original_completed_count,
                    projected_tool_message_count=projected_count,
                    tool_content_chars_removed=removed_chars,
                    evidence_excerpt_chars_removed=excerpt_chars_removed,
                    evidence_records_omitted_by_budget=records_omitted,
                    historical_turn_levels=tuple(turn_levels.items()),
                )
                if budget_report.estimated_input_tokens <= active_limit_tokens:
                    selected = candidate
                    break
            else:
                if active_limit_tokens < budget.input_limit_tokens:
                    active_limit_tokens = budget.input_limit_tokens
                    continue
                minimal_history_tokens = counter.count(
                    list(segment_current_turn(selected).completed)
                )
                reason = (
                    "HISTORY_QUESTIONS_TOO_LARGE"
                    if turn_memory_mode
                    and turn_levels
                    and all(level == "L3" for level in turn_levels.values())
                    and fixed_tokens
                    + budget_report.current_user_tokens
                    + minimal_history_tokens
                    > budget.input_limit_tokens
                    else "CURRENT_TURN_CONTEXT_TOO_LARGE"
                )
            if budget_report.estimated_input_tokens <= active_limit_tokens:
                break
        raise ContextBudgetExceeded(
            reason, replace(budget_report, outcome=reason.lower())
        )

    if budget_report is not None and historical_evidence_omitted_by_budget:
        budget_report = replace(
            budget_report,
            evidence_records_omitted_by_budget=(
                budget_report.evidence_records_omitted_by_budget
                + historical_evidence_omitted_by_budget
            ),
            projection_reasons=budget_report.projection_reasons
            + ("historical_evidence_budget",),
        )
    return ContextSelection(
        messages=selected,
        historical_evidence_text=historical_evidence_text,
        historical_evidence_omitted_by_budget=historical_evidence_omitted_by_budget,
        historical_references=historical_references,
        budget_report=budget_report,
        completed_message_count=len(original_segments.completed),
        current_turn_message_count=len(original_segments.current),
        history_truncated=history_truncated
        or any(level != "L0" for level in turn_levels.values())
        or bool(budget_report and budget_report.dropped_completed_message_count),
        historical_turn_levels=tuple(turn_levels.items()),
    )
