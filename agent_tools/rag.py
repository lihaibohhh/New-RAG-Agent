"""LangChain Tool 到统一 RAG 查询服务的薄适配层。"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from langchain_core.tools import tool

from knowledge.contracts import DocumentScope, KnowledgeValidationError, RetrievalResult
from knowledge.services import RagService
from agent_tools.contracts.results import tool_error as _err
from agent_tools.contracts.results import tool_success as _ok
from agent_tools.contracts.retry import with_retry
from agent_tools.contracts.table_evidence import table_evidence_item


TOOL_NAME = "query_internal_knowledge"

_DESCRIPTION = (
    "【知识库范围】当前私有知识库收录行业研究报告、行业周报/月报、策略报告、"
    "白皮书和政策解读。\n"
    "【触发条件】用户询问行业规模、供需、价格与景气、产业链、竞争格局、政策、"
    "技术趋势，或需要核对行业报告中的指标和图表证据时优先调用。\n"
    "【不触发条件】通用概念解释、超出已入库行业范围，或用户明确要求互联网最新信息时不使用。\n"
    "【输入】使用行业/市场 + 研究主题 + 时间范围等精炼关键词。\n"
    "【输出】data.results 返回正文、来源文档、页码和 chunk_id；"
    "has_relevant_content=False 时禁止根据知识库编造答案；任何结论都只能依据实际可见证据。"
    "\n【读表】已有表格证据提示时，传table_chunk_id及table_block_id读取父表，"
    "row_start/row_end采用0起始右开区间；可按next_row_start继续读取。"
    "部分行不能用于全表计数、筛选或排名，未知期间/单位不得猜测。"
    "\n【限定范围】可传source_file或document_id及page_start/page_end，在指定文档和PDF物理页闭区间内双路召回。"
    "默认允许同文档邻接上下文跨页；用户明确只依据指定页时传strict_pages=True。"
    "指定位置直接读取请用read_internal_evidence(action=page)，不要用搜索代替全页读取。"
)


def create_rag_tool(
    *,
    retrieval_service: RagService,
    max_retries: int,
    timeout: float,
):
    """创建只依赖已注入 RetrievalService 提供者的 Agent Tool。

    Adapter 不再知道 RAG Runtime 的全局容器；服务选择、重试与超时
    参数由顶层 Composition Root 在组装时确定。
    """

    @tool(description=_DESCRIPTION)
    @with_retry(
        tool_name=TOOL_NAME,
        max_retries=max_retries,
        timeout=timeout,
        # 模型计算超时后底层线程不能被安全终止，禁止立即重复提交计算。
        retry_on=(ConnectionError, OSError),
        retry_timeouts=False,
    )
    async def query_internal_knowledge(
        query: str = "", table_chunk_id: str | None = None,
        table_block_id: str | None = None, row_start: int = 0,
        row_end: int | None = None,
        source_file: str | None = None, document_id: str | None = None,
        page_start: int | None = None, page_end: int | None = None,
        strict_pages: bool = False,
    ) -> dict:
        """调用已注入的 RagService，并转换为 Tool 返回结构。"""
        q = (query or "").strip()
        if not q and table_chunk_id is None:
            return _err(
                tool_name=TOOL_NAME,
                query=q,
                code="BAD_INPUT",
                message="检索词不能为空",
            )

        try:
            scope = None
            if any(value is not None for value in (source_file, document_id, page_start, page_end)) or strict_pages:
                scope = DocumentScope(document_id, source_file, page_start, page_end, strict_pages)
            if table_chunk_id is not None:
                if scope is not None:
                    raise KnowledgeValidationError("兼容读表不能同时指定搜索范围；请使用read_internal_evidence")
                items = await retrieval_service.read_table_evidence(
                    table_chunk_id, table_block_id=table_block_id,
                    row_start=row_start, row_end=row_end, max_chars=2000,
                )
                return _ok(
                    tool_name=TOOL_NAME, query=q,
                    data={"results": [{**table_evidence_item(i), "role": "anchor"} for i in items],
                          "has_relevant_content": bool(items)},
                    meta={"result_kind": "knowledge_retrieval", "stage": "table_read",
                          "has_relevant_content": bool(items), "retrieved_count": len(items)},
                )
            result = await retrieval_service.search(q, top_k=3, **({"scope": scope} if scope else {}))
            payload = _to_tool_payload(result)
            if scope is not None:
                payload["meta"]["scope"] = asdict(scope)
            return payload
        except KnowledgeValidationError as exc:
            return _err(
                tool_name=TOOL_NAME,
                query=q,
                code="BAD_INPUT",
                message=str(exc),
            )
        except (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError):
            raise
        except Exception as exc:
            return _err(
                tool_name=TOOL_NAME,
                query=q,
                code="RAG_SEARCH_FAILED",
                message=f"知识库检索失败: {type(exc).__name__}: {exc}",
            )

    return query_internal_knowledge


def _to_tool_payload(result: RetrievalResult) -> dict:
    results: list[dict] = []
    for chunk in result.chunks:
        item = chunk.to_dict()
        page = chunk.source_page
        pages = tuple(sorted(set(p for p in chunk.source_pages if p >= 1)))
        if len(pages) > 1:
            label = (f"{pages[0]}—{pages[-1]}" if pages == tuple(range(pages[0], pages[-1] + 1))
                     else "、".join(str(p) for p in pages))
            prefix = f"[来源：{chunk.source_file}  第 {label} 页]"
        elif page is not None and page >= 1:
            prefix = f"[来源：{chunk.source_file}  第 {page} 页]"
        else:
            prefix = f"[来源：{chunk.source_file}]"
        item["content"] = f"{prefix}\n{chunk.content}"
        results.append(item)

    has_content = result.has_relevant_content
    return _ok(
        tool_name=TOOL_NAME,
        query=result.query,
        data={
            "results": results,
            "has_relevant_content": has_content,
        },
        meta={
            "result_kind": "knowledge_retrieval",
            "has_relevant_content": has_content,
            "retrieved_count": len(results),
            "candidates_count": result.candidates_count,
            "reranked_count": result.reranked_count,
            "stage": result.stage,
            "cache_hit": result.cache_hit,
            "cache_tier": result.cache_tier,
            "matched_query_id": result.matched_query_id,
            "best_similarity": result.best_similarity,
            "top_score": round(result.top_score, 4),
            "timings": result.timings,
        },
    )


__all__ = ["create_rag_tool"]
