"""执行前约束调用方显式指定的本轮知识范围，不猜测自然语言意图。"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from knowledge.contracts import DocumentScope, KnowledgeValidationError
from react_agent.agent.contracts.dependencies import AgentDependencies


def _same_source(requested: str, bound: str) -> bool:
    return requested == bound or ("/" not in requested and requested == bound.rsplit("/", 1)[-1])


def _merge(bound: DocumentScope, args: dict[str, Any]) -> DocumentScope:
    values = asdict(bound)
    for key in ("document_id", "source_file"):
        value = args.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise KnowledgeValidationError("文档定位必须是字符串")
        value = value.strip().replace("\\", "/")
        current = values[key]
        if current and not (value == current or (key == "source_file" and _same_source(value, current))):
            raise KnowledgeValidationError("目标文档超出本轮指定范围")
        values[key] = current or value
    start = args.get("page_start")
    end = args.get("page_end")
    if start is not None or end is not None:
        values.update(page_start=start, page_end=end)
    values["strict_pages"] = bound.strict_pages or args.get("strict_pages", False)
    requested = DocumentScope(**values)
    if bound.page_start is not None and (
        requested.page_start < bound.page_start or requested.page_end > bound.page_end
    ):
        raise KnowledgeValidationError("目标页码超出本轮指定范围，不能自动扩大检索")
    return requested


async def constrain_call(
    call: dict[str, Any], bound: DocumentScope, dependencies: AgentDependencies,
) -> dict[str, Any]:
    """返回有效参数；身份无法核实时拒绝执行，保留协议调用 ID。"""
    name = call["name"]
    args = dict(call.get("args") or {})
    if name == "search_knowledge_base":
        raise KnowledgeValidationError("本轮已限定知识范围，请使用search_document_knowledge")
    if name == "search_document_knowledge":
        args.update(asdict(_merge(bound, args)))
    elif name == "read_internal_evidence":
        anchor = args.get("anchor_chunk_id")
        if anchor:
            if any(args.get(key) is not None for key in ("source_file", "document_id", "page_start", "page_end")):
                raise KnowledgeValidationError("锚点与文档位置不能混用")
            if anchor.startswith("page_scope:"):
                located = DocumentScope.from_anchor(anchor)
                args["anchor_chunk_id"] = _merge(bound, asdict(located)).anchor_id()
            else:
                if dependencies.chunk_reader is None:
                    raise KnowledgeValidationError("无法核实锚点所属范围，请改用文档及页码定位")
                chunks = await dependencies.chunk_reader([anchor])
                chunk = next((item for item in chunks if item.chunk_id == anchor), None)
                if chunk is None:
                    raise KnowledgeValidationError("锚点不存在，无法核实范围")
                metadata = chunk.metadata
                source = metadata.source_file.replace("\\", "/")
                if bound.document_id and metadata.get("document_id") != bound.document_id:
                    raise KnowledgeValidationError("锚点不属于本轮指定文档")
                if bound.source_file and not _same_source(bound.source_file, source):
                    raise KnowledgeValidationError("锚点不属于本轮指定文档")
                pages = metadata.source_pages or ((metadata.source_page,) if metadata.source_page else ())
                if not bound.includes_pages(pages):
                    raise KnowledgeValidationError("锚点页码超出本轮指定范围")
            args["strict_pages"] = bound.strict_pages or args.get("strict_pages", False)
        else:
            args.update(asdict(_merge(bound, args)))
    elif name in dependencies.knowledge_tool_names():
        # 未声明范围契约的知识工具不能绕过范围检查。
        raise KnowledgeValidationError("该知识工具不支持本轮范围契约，请使用限定搜索或证据读取入口")
    return {**call, "args": args}
