"""只在模型输入副本中补充邻居，原始工具消息及证据账本保持 Top-K。"""

from __future__ import annotations

import json
import logging
from dataclasses import replace

from langchain_core.messages import ToolMessage

from agent_tools.contracts.results import decode_tool_result
from agent_tools.contracts.table_evidence import table_evidence_item
from knowledge.contracts import StoredChunk
from react_agent.agent.contracts.dependencies import AgentDependencies
from react_agent.agent.contracts.state import State
from react_agent.agent.context_management.segmentation import segment_current_turn
from react_agent.agent.tool_flow import decode_retrieval_outcome

logger = logging.getLogger(__name__)

# 初版只自动补充能完整展示的短表；来源与提示文字也计入单表预算。
_AUTO_TABLE_MAX_CHARS = 1200
_AUTO_TABLE_MAX_COUNT = 2
_AUTO_TEXT_MAX_COUNT = 6
_AUTO_CONTEXT_MAX_CHARS = 16000


def _pages(chunk: StoredChunk) -> tuple[int, ...]:
    return chunk.metadata.source_pages or (
        (chunk.metadata.source_page,) if chunk.metadata.source_page is not None else ()
    )


def _eligible(chunk: StoredChunk) -> bool:
    metadata = chunk.metadata
    return bool(
        metadata.doc_type == "text" and metadata.get("document_id")
        and metadata.get("adjacency_version") == 3 and metadata.get("section_id")
        and metadata.get("quality_state") == "usable"
        and metadata.get("role") not in {"heading", "caption", "toc", "furniture"}
        and _pages(chunk) and chunk.content.strip()
    )


def _valid_neighbor(anchor: StoredChunk, neighbor: StoredChunk, role: str) -> bool:
    if not _eligible(neighbor):
        return False
    if any(anchor.metadata.get(key) != neighbor.metadata.get(key)
           for key in ("document_id", "section_id")):
        return False
    if anchor.metadata.source_file != neighbor.metadata.source_file:
        return False
    reverse = "next_chunk_id" if role == "previous" else "previous_chunk_id"
    if neighbor.metadata.get(reverse) != anchor.chunk_id:
        return False
    left, right = (neighbor, anchor) if role == "previous" else (anchor, neighbor)
    return 0 <= min(_pages(right)) - max(_pages(left)) <= 1


async def expand_neighbor_context(
    state: State, dependencies: AgentDependencies
) -> State:
    """当前轮共享六个正文、两张完整短表及字符额度；只读取可靠的一跳关系。"""
    enabled = dependencies.config.enable_neighbor_context
    reader = dependencies.chunk_reader if enabled else None
    messages = list(state.messages)
    start = len(segment_current_turn(messages).completed)
    names = dependencies.knowledge_tool_names()
    anchor_ids: set[str] = set()
    for message in messages[start:]:
        if isinstance(message, ToolMessage) and message.name in names:
            try:
                outcome = decode_retrieval_outcome(message.content)
                if outcome is not None and outcome.ok:
                    anchor_ids.update(
                        item.chunk_id for item in outcome.evidence if item.chunk_id
                    )
            except (TypeError, ValueError):
                continue
    seen_turn = set(anchor_ids)
    table_keys_turn: set[tuple[str, str]] = set()
    text_count = table_count = extra_chars = 0
    for index in range(start, len(messages)):
        message = messages[index]
        if not isinstance(message, ToolMessage) or message.name not in names:
            continue
        if reader is None:
            continue
        try:
            payload = decode_tool_result(message.content)
            scope = (payload.get("meta") or {}).get("scope") or {}
            if scope.get("strict_pages"):
                continue
            outcome = decode_retrieval_outcome(message.content)
            if outcome is None or not outcome.ok or not outcome.evidence:
                continue
            anchors = {
                item.chunk_id: item for item in outcome.evidence if item.chunk_id
            }
            # 原始 Top-K 通常很小；异常旧消息超出批量限制时不扩展。
            if not anchors or len(anchors) > 100:
                continue
            stored = {item.chunk_id: item for item in await reader(list(anchors))}
            seen = set(seen_turn)
            candidates: dict[str, list[tuple[str, str]]] = {}
            for anchor_id in anchors:
                anchor = stored.get(anchor_id)
                if (anchor is None or not _eligible(anchor)
                        or anchor.metadata.source_file != anchors[anchor_id].source_file):
                    continue
                for key, role in (
                    ("previous_chunk_id", "previous"),
                    ("next_chunk_id", "next"),
                ):
                    neighbor_id = anchor.metadata.get(key)
                    if (
                        not isinstance(neighbor_id, str)
                        or not neighbor_id
                        or neighbor_id in anchor_ids
                    ):
                        continue
                    candidates.setdefault(neighbor_id, []).append((anchor_id, role))
            neighbors = {
                item.chunk_id: item for item in await reader(list(candidates))
            } if candidates and len(candidates) <= 100 else {}
            additions = []
            for neighbor_id, relations in candidates.items():
                neighbor = neighbors.get(neighbor_id)
                if (
                    neighbor is None
                    or neighbor_id in seen
                    or neighbor.metadata.doc_type != "text"
                    or not neighbor.content.strip()
                ):
                    continue
                valid = [
                    (anchor_id, role)
                    for anchor_id, role in relations
                    if _valid_neighbor(stored[anchor_id], neighbor, role)
                ]
                if not valid:
                    continue
                anchor_id, role = valid[0]
                addition = {
                    "chunk_id": neighbor_id,
                    "source": neighbor.metadata.source_file,
                    "page": neighbor.metadata.source_page,
                    "source_pages": list(neighbor.metadata.source_pages),
                    "content": f"[相邻{'上文' if role == 'previous' else '下文'}，关联命中 {anchor_id}]\n{neighbor.content}",
                    "role": "neighbor",
                    "position": role,
                    "anchor_chunk_id": anchor_id,
                }
                if (text_count + len(additions) >= _AUTO_TEXT_MAX_COUNT
                        or extra_chars + sum(len(a["content"]) for a in additions)
                        + len(addition["content"]) > _AUTO_CONTEXT_MAX_CHARS):
                    continue
                additions.append(addition)
                seen.add(neighbor_id)
            table_reader = dependencies.table_reader
            if table_reader is not None:
                sources = [(item, identifier) for identifier, item in stored.items()
                           if identifier in anchors
                           and _eligible(item)
                           and item.metadata.source_file == anchors[identifier].source_file]
                sources.extend(
                    (neighbors[item["chunk_id"]], item["anchor_chunk_id"])
                    for item in additions
                )
                table_keys = set(table_keys_turn)
                added_tables = 0
                for source, attachment_id in sources:
                    if table_count + added_tables >= _AUTO_TABLE_MAX_COUNT:
                        break
                    if source.metadata.doc_type != "text" or not source.metadata.get("adjacent_table_block_ids_json"):
                        continue
                    try:
                        tables = await table_reader(
                            source.chunk_id, row_start=0, max_chars=_AUTO_TABLE_MAX_CHARS,
                        )
                        for table in tables:
                            key = (table.document_id, table.table_block_id)
                            if key in table_keys or table_count + added_tables >= _AUTO_TABLE_MAX_COUNT:
                                continue
                            if table.source_file != source.metadata.source_file:
                                continue
                            if (table.document_id != source.metadata.get("document_id")
                                    or table.anchor_chunk_id != source.chunk_id
                                    or set(table.source_pages) != set(_pages(source))
                                    or not _referenced_table(source, table.table_block_id)):
                                continue
                            # 始终从头试读一次，部分行及续读提示不自动送入模型。
                            if (table.truncated or table.next_row_start is not None
                                    or "table_relations_unconfirmed" in table.issues
                                    or "table_headers_unknown" in table.issues):
                                continue
                            addition = table_evidence_item(table)
                            if len(addition["content"]) > _AUTO_TABLE_MAX_CHARS:
                                continue
                            if (extra_chars + sum(len(a["content"]) for a in additions)
                                    + len(addition["content"]) > _AUTO_CONTEXT_MAX_CHARS):
                                continue
                            addition["attachment_anchor_id"] = attachment_id
                            additions.append(addition)
                            table_keys.add(key)
                            added_tables += 1
                    except Exception as exc:
                        logger.warning("表格补充读取失败，保留原始结果：%s", type(exc).__name__)
            if not additions:
                continue
            payload = decode_tool_result(message.content)
            original = payload["data"]["results"]
            grouped: dict[str, list[dict]] = {}
            for item in additions:
                grouped.setdefault(
                    item.get("attachment_anchor_id", item["anchor_chunk_id"]), []
                ).append(item)
            results = []
            for raw in original:
                anchor_id = raw.get("chunk_id", "")
                group = grouped.get(anchor_id, [])
                results.extend(item for item in group if item["position"] == "previous")
                results.append({**raw, "role": "anchor"})
                results.extend(item for item in group if item["position"] == "next")
            payload["data"]["results"] = results
            payload.setdefault("meta", {}).update(
                anchor_count=len(original),
                neighbor_count=sum(item.get("supplement_kind") != "table" for item in additions),
                table_count=sum(item.get("supplement_kind") == "table" for item in additions),
                total_results=len(results),
                transient_neighbor_expansion=True,
                visible_results=len(results),
                kept_results=len(results),
            )
            messages[index] = message.model_copy(
                update={"content": json.dumps(payload, ensure_ascii=False)}
            )
            seen_turn.update(item["chunk_id"] for item in additions)
            for item in additions:
                if item.get("supplement_kind") == "table":
                    table_count += 1
                    table_keys_turn.add((item["document_id"], item["table_block_id"]))
                else:
                    text_count += 1
                extra_chars += len(item["content"])
        except Exception as exc:
            logger.warning("邻居读取失败，沿用 Top-K：%s", type(exc).__name__)
    return replace(state, messages=_deduplicate_current_rag(messages, start, names))


def _referenced_table(source: StoredChunk, table_id: str) -> bool:
    try:
        references = json.loads(source.metadata.get("adjacent_table_block_ids_json", "[]"))
    except (TypeError, ValueError):
        return False
    return isinstance(references, list) and table_id in references


def _deduplicate_current_rag(messages: list, start: int, names: frozenset[str]) -> list:
    """跨当前轮工具消息去重，保留协议外壳并将重复命中关联到正文所有者。"""
    payloads = {}
    occurrences: dict[str, list[tuple[int, int, dict]]] = {}
    for index in range(start, len(messages)):
        message = messages[index]
        if not isinstance(message, ToolMessage) or message.name not in names:
            continue
        try:
            payload = decode_tool_result(message.content)
            outcome = decode_retrieval_outcome(payload)
        except (TypeError, ValueError):
            continue
        if outcome is None or not outcome.ok:
            continue
        payloads[index] = payload
        for position, item in enumerate(payload.get("data", {}).get("results", [])):
            if (
                isinstance(item, dict)
                and item.get("chunk_id")
                and str(item.get("content") or "").strip()
            ):
                occurrences.setdefault(item["chunk_id"], []).append(
                    (index, position, item)
                )
    owners = {}
    for identifier, entries in occurrences.items():
        # Anchor 优先；同为 Anchor 时保留更完整的可见正文，不从库中补写旧正文。
        owners[identifier] = max(
            entries,
            key=lambda entry: (
                entry[2].get("role") != "neighbor",
                not entry[2].get("content_truncated", False),
                len(entry[2].get("content", "")),
            ),
        )[:2]
    for index, payload in payloads.items():
        results = payload["data"]["results"]
        kept, references = [], []
        for position, item in enumerate(results):
            identifier = item.get("chunk_id") if isinstance(item, dict) else None
            owner = owners.get(identifier)
            if owner is None or owner == (index, position):
                if identifier and len(occurrences[identifier]) > 1:
                    item = {
                        **item,
                        "retrieval_queries": list(
                            dict.fromkeys(
                                payloads[i].get("query", "")
                                for i, _, _ in occurrences[identifier]
                            )
                        ),
                    }
                kept.append(item)
            else:
                references.append(
                    {
                        "chunk_id": identifier,
                        "tool_call_id": messages[owner[0]].tool_call_id,
                    }
                )
        if not references and not any(
            len(occurrences.get(item.get("chunk_id"), [])) > 1
            for item in kept
            if isinstance(item, dict)
        ):
            continue
        payload["data"]["results"] = kept
        payload["data"]["has_visible_content"] = any(
            item.get("content") for item in kept if isinstance(item, dict)
        )
        meta = payload.setdefault("meta", {})
        meta.update(
            original_anchor_count=meta.get("anchor_count", len(results)),
            anchor_count=sum(
                item.get("role") != "neighbor"
                for item in kept
                if isinstance(item, dict)
            ),
            neighbor_count=sum(
                item.get("role") == "neighbor" and item.get("supplement_kind") != "table"
                for item in kept
                if isinstance(item, dict)
            ),
            table_count=sum(
                item.get("supplement_kind") == "table"
                for item in kept if isinstance(item, dict)
            ),
            total_results=len(kept),
            visible_results=len(kept),
            kept_results=len(kept),
            has_visible_content=payload["data"]["has_visible_content"],
            deduplicated_references=references,
            transient_cross_rag_deduplication=True,
        )
        messages[index] = messages[index].model_copy(
            update={"content": json.dumps(payload, ensure_ascii=False)}
        )
    return messages
