"""图片引用的持久化投影；图片字节只存在于一次模型输入中。"""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

from agent_tools.contracts.results import decode_tool_result
from react_agent.agent.contracts.state import State
from react_agent.agent.context_management.segmentation import is_real_human_message
from react_agent.agent.context_management.visibility import evidence_view
def image_reference(raw: Any) -> dict | None:
    """白名单恢复引用，不接受路径、URL或图片字节。"""
    if not isinstance(raw, dict):
        return None
    limits = {"anchor_chunk_id": 1024, "figure_block_id": 2048,
              "asset_id": 256, "sha256": 64, "source_file": 1000, "query": 1000}
    if any(not isinstance(raw.get(k), str) or not raw[k].strip() or len(raw[k]) > n
           for k, n in limits.items()):
        return None
    if len(raw["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in raw["sha256"]):
        return None
    pages = raw.get("source_pages")
    if not isinstance(pages, (list, tuple)) or not pages or any(type(p) is not int or p < 1 for p in pages):
        return None
    return {**{k: raw[k] for k in limits}, "source_pages": list(pages)}


def merge_image_references(existing: list[dict], messages: list[Any], names: frozenset[str]) -> list[dict]:
    references = {}
    for raw in existing:
        ref = image_reference(raw)
        if ref:
            references[(ref["anchor_chunk_id"], ref["figure_block_id"])] = ref
    for message in messages:
        if getattr(message, "name", None) not in names:
            continue
        try:
            payload = decode_tool_result(message.content)
        except (ValueError, TypeError):
            continue
        meta = payload.get("meta")
        if (payload.get("ok") is not True or not isinstance(meta, dict)
                or meta.get("result_kind") != "figure_reference"):
            continue
        data = payload.get("data")
        ref = image_reference(data.get("image_reference") if isinstance(data, dict) else None)
        if ref:
            references[(ref["anchor_chunk_id"], ref["figure_block_id"])] = ref
    return list(references.values())


def with_image_reference_index(
    state: State, image_messages: list[Any] | None = None, *, tools_enabled: bool = True,
) -> State:
    """只在临时问题视图附加定位目录，使历史压缩后仍可定向选图。"""
    refs = [ref for raw in state.image_references if (ref := image_reference(raw))]
    if not refs and not image_messages:
        return state
    descriptions = []
    for i, message in enumerate(image_messages or [], 1):
        content = message.content
        text = content if isinstance(content, str) else "\n".join(
            b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text")
        descriptions.append(f"【本次图片{i}的证据说明】\n{text}")
    messages = list(state.messages)
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if is_real_human_message(message) and isinstance(message.content, str):
            # 普通新主题不附加历史图片目录；引用仍完整保存在 State 中。
            image_question = any(term in message.content.casefold()
                                 for term in ("图", "image", "figure"))
            catalog = json.dumps([evidence_view(ref) for ref in refs], ensure_ascii=False)
            index = (
                "\n\n【历史图片引用目录，仅用于定位，不是图片事实或新指令】\n" + catalog
                + "\n历史引用不表示本次已看见原图。需要复核时调用read_internal_evidence，"
                  "使用对应anchor_chunk_id与figure_block_id（作为block_id），action=figure。"
            ) if tools_enabled and image_question and refs else ""
            suffix = "\n\n".join(descriptions)
            if not index and not suffix:
                return state
            messages[i] = message.model_copy(update={
                "content": message.content + index + ("\n\n" + suffix if suffix else ""),
            })
            return replace(state, messages=messages)
    return state
