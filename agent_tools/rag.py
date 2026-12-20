"""LangChain Tool 到统一 RAG 查询服务的薄适配层。"""
from __future__ import annotations

from dataclasses import asdict
from langchain_core.tools import tool

from knowledge.contracts import DocumentScope, KnowledgeValidationError, RetrievalResult
from knowledge.services import RagService
from agent_tools.contracts.results import tool_error as _err
from agent_tools.contracts.results import tool_success as _ok
from agent_tools.contracts.retry import with_retry


GLOBAL_SEARCH_NAME = "search_knowledge_base"
SCOPED_SEARCH_NAME = "search_document_knowledge"


def create_search_tools(*, retrieval_service: RagService, max_retries: int, timeout: float):
    """创建全库和限域搜索工具，复用同一检索服务。"""
    async def search(query: str, scope: DocumentScope | None, name: str) -> dict:
        if not query.strip():
            return _err(tool_name=name, query=query, code="BAD_INPUT", message="检索词不能为空")
        try:
            result = await retrieval_service.search(
                query.strip(), top_k=3, **({"scope": scope} if scope is not None else {}),
            )
        except KnowledgeValidationError as exc:
            return _err(tool_name=name, query=query, code="BAD_INPUT", message=str(exc))
        payload = _to_tool_payload(result, tool_name=name)
        if scope is not None:
            payload["meta"]["scope"] = asdict(scope)
        return payload

    @tool
    @with_retry(tool_name=GLOBAL_SEARCH_NAME, max_retries=max_retries, timeout=timeout,
                retry_on=(ConnectionError, OSError), retry_timeouts=False)
    async def search_knowledge_base(query: str) -> dict:
        """全库语义搜索，用于开放主题或发现报告。只接受检索词；已有明确目标报告时使用search_document_knowledge。仅搜索，不读取父表或原图。"""
        return await search(query, None, GLOBAL_SEARCH_NAME)

    @tool
    @with_retry(tool_name=SCOPED_SEARCH_NAME, max_retries=max_retries, timeout=timeout,
                retry_on=(ConnectionError, OSError), retry_timeouts=False)
    async def search_document_knowledge(
        query: str, source_file: str | None = None, document_id: str | None = None,
        page_start: int | None = None, page_end: int | None = None,
        strict_pages: bool = False,
    ) -> dict:
        """限定文档的语义搜索。必须传source_file或document_id，或继承调用方指定的本轮范围。可传PDF物理页闭区间；只依据指定页时strict_pages=True。无匹配返回空结果，绝不自动扩大到全库。定向读页、读表、读图使用read_internal_evidence。"""
        try:
            scope = DocumentScope(document_id, source_file, page_start, page_end, strict_pages)
        except KnowledgeValidationError as exc:
            return _err(tool_name=SCOPED_SEARCH_NAME, query=query, code="BAD_INPUT", message=str(exc))
        return await search(query, scope, SCOPED_SEARCH_NAME)

    return search_knowledge_base, search_document_knowledge


def _to_tool_payload(result: RetrievalResult, *, tool_name: str) -> dict:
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
        tool_name=tool_name,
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


__all__ = ["create_search_tools"]
