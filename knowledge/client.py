"""Knowledge Service 的底层 HTTP 协议客户端。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from knowledge.contracts import (
    DocumentScope,
    PageContent,
    EvaluationRetrievalResult,
    IngestionReport,
    KnowledgeNotReadyError,
    KnowledgeValidationError,
    RagHealthStatus,
    RetrievalResult,
    StoredChunk,
    TableEvidence,
    FigureEvidence,
    PageEvidence,
    WarmupStatus,
    normalize_chunk_ids,
)
from knowledge.services import IngestionService, RagService
from knowledge.settings import KnowledgeClientSettings, load_client_settings
from knowledge.transport import (
    PageContentRequest,
    page_content_from_payload,
    DecodedChunkPage,
    EvaluationSearchRequest,
    IngestionRequest,
    InvalidateRequest,
    SearchRequest,
    TableEvidenceRequest,
    PageEvidenceRequest,
    page_evidence_from_payload,
    figure_evidence_from_payload,
    table_evidence_from_payload,
    WarmupRequest,
    evaluation_result_from_payload,
    health_status_from_payload,
    ingestion_report_from_payload,
    retrieval_result_from_payload,
    stored_chunk_page_from_payload,
    warmup_response_to_payload,
    warmup_status_from_payload,
)


_RequestT = TypeVar("_RequestT", bound=BaseModel)


def _validated_request(
    request_type: type[_RequestT],
    **values: Any,
) -> _RequestT:
    try:
        return request_type(**values)
    except ValidationError as exc:
        raise KnowledgeValidationError(
            f"Knowledge Service 请求参数不符合 {request_type.__name__}: {exc}"
        ) from exc


class _KnowledgeHttpTransport:
    """RAG与建库客户端共享的HTTP传输实现。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout: float = 150.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        normalized = base_url.strip().rstrip("/")
        if not normalized:
            raise ValueError("Knowledge Service base_url 不能为空")
        headers = {}
        if api_key:
            headers["X-Knowledge-Service-Key"] = api_key
        self._base_url = normalized
        self._headers = headers
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=normalized,
            headers=headers,
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    def _request_sync(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            with httpx.Client(
                base_url=self._base_url,
                headers=self._headers,
                timeout=httpx.Timeout(self._timeout),
            ) as client:
                response = client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ConnectionError(f"Knowledge Service 请求失败: {exc}") from exc
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except Exception:
                detail = response.text
            message = (
                f"Knowledge Service 返回 HTTP {response.status_code}: "
                f"{detail or response.reason_phrase}"
            )
            if response.status_code in {400, 422}:
                raise KnowledgeValidationError(message)
            if response.status_code == 503:
                raise KnowledgeNotReadyError(message)
            raise RuntimeError(message)
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Knowledge Service 返回了非对象 JSON")
        return payload

    async def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ConnectionError(f"Knowledge Service 请求失败: {exc}") from exc
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except Exception:
                detail = response.text
            message = (
                f"Knowledge Service 返回 HTTP {response.status_code}: "
                f"{detail or response.reason_phrase}"
            )
            if response.status_code in {400, 422}:
                raise KnowledgeValidationError(message)
            if response.status_code == 503:
                raise KnowledgeNotReadyError(message)
            raise RuntimeError(message)
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Knowledge Service 返回了非对象 JSON")
        return payload

    async def close(self) -> None:
        await self._client.aclose()


class HttpRagService(_KnowledgeHttpTransport):
    """直接实现RAG公共契约的Knowledge HTTP客户端。"""

    async def read_page_evidence(self, anchor_chunk_id: str, *, offset: int = 0, max_chars: int = 4000) -> PageContent | None:
        body = _validated_request(PageContentRequest, anchor_chunk_id=anchor_chunk_id, offset=offset, max_chars=max_chars)
        return page_content_from_payload(await self._request("POST", "/api/v1/page-content", json=body.model_dump(mode="json")))

    async def list_page_evidence(self, anchor_chunk_id: str) -> tuple[PageEvidence,...]:
        body=_validated_request(PageEvidenceRequest,anchor_chunk_id=anchor_chunk_id)
        return page_evidence_from_payload(await self._request("POST","/api/v1/page-evidence",json=body.model_dump(mode="json")))

    async def read_figure_evidence(self, anchor_chunk_id: str, figure_block_id: str) -> FigureEvidence | None:
        body=_validated_request(PageEvidenceRequest,anchor_chunk_id=anchor_chunk_id,figure_block_id=figure_block_id)
        return figure_evidence_from_payload(await self._request("POST","/api/v1/figure-evidence",json=body.model_dump(mode="json")))

    async def read_table_evidence(
        self, anchor_chunk_id: str, *, table_block_id: str | None = None,
        row_start: int = 0, row_end: int | None = None, max_chars: int = 4000,
        page_scope: bool = False, row_query: str = "",
    ) -> tuple[TableEvidence, ...]:
        request = _validated_request(
            TableEvidenceRequest, anchor_chunk_id=anchor_chunk_id,
            table_block_id=table_block_id, row_start=row_start,
            row_end=row_end, max_chars=max_chars,
            page_scope=page_scope, row_query=row_query,
        )
        payload = await self._request("POST", "/api/v1/table-evidence", json=request.model_dump(mode="json"))
        return table_evidence_from_payload(payload)

    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> tuple[StoredChunk, ...]:
        identifiers = normalize_chunk_ids(chunk_ids)
        if not identifiers:
            return ()
        payload = await self._request(
            "GET", "/api/v1/admin/chunks",
            params=[("chunk_ids", identifier) for identifier in identifiers],
        )
        page = stored_chunk_page_from_payload(payload)
        found = {item.chunk_id: item for item in page.items}
        return tuple(found[identifier] for identifier in identifiers if identifier in found)

    async def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        use_query_cache: bool = True,
        retrieval_mode: str = "hybrid",
        scope: DocumentScope | None = None,
    ) -> RetrievalResult:
        request = _validated_request(
            SearchRequest,
            query=query,
            top_k=top_k,
            filters=filters,
            use_query_cache=use_query_cache,
            retrieval_mode=retrieval_mode,
            scope=scope,
        )
        payload = await self._request(
            "POST",
            "/api/v1/retrieval/search",
            json=request.model_dump(mode="json"),
        )
        return retrieval_result_from_payload(payload, fallback_query=request.query)

    async def evaluation_search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        retrieval_mode: str = "hybrid",
        use_query_cache: bool = False,
        scope: DocumentScope | None = None,
    ) -> EvaluationRetrievalResult:
        if use_query_cache:
            raise KnowledgeValidationError("评测检索管道不允许使用语义查询缓存")
        request = _validated_request(
            EvaluationSearchRequest,
            query=query,
            top_k=top_k,
            filters=filters,
            retrieval_mode=retrieval_mode,
            scope=scope,
        )
        payload = await self._request(
            "POST",
            "/api/v1/evaluation/retrieval/trace",
            json=request.model_dump(mode="json"),
        )
        return evaluation_result_from_payload(
            payload,
            fallback_query=request.query,
            fallback_retrieval_mode=request.retrieval_mode,
        )

    async def _request_warmup(
        self,
        *,
        wait_seconds: int | float = 20,
        force: bool = False,
    ) -> dict[str, Any]:
        request = _validated_request(
            WarmupRequest,
            wait_seconds=wait_seconds,
            force=force,
        )
        return warmup_response_to_payload(
            await self._request(
                "POST",
                "/api/v1/runtime/warmup",
                json=request.model_dump(mode="json"),
            )
        )

    async def warmup(self) -> WarmupStatus:
        return warmup_status_from_payload(await self._request_warmup(wait_seconds=120))

    async def start_warmup(self, force: bool = False) -> dict[str, Any]:
        return await self._request_warmup(wait_seconds=0, force=force)

    async def get_warmup_status(self) -> dict[str, Any]:
        return warmup_response_to_payload(
            await self._request("GET", "/api/v1/runtime/warmup")
        )

    async def ensure_ready(
        self,
        wait_seconds: int | float = 20,
    ) -> dict[str, Any]:
        return await self._request_warmup(wait_seconds=wait_seconds)

    async def health(self) -> RagHealthStatus:
        return health_status_from_payload(
            await self._request("GET", "/api/v1/admin/health")
        )

    async def invalidate(self, knowledge_base_id: str = "default") -> None:
        request = _validated_request(
            InvalidateRequest,
            knowledge_base_id=knowledge_base_id,
        )
        await self._request(
            "POST",
            "/api/v1/admin/cache/invalidate",
            json=request.model_dump(mode="json"),
        )

    async def _list_chunks_page(
        self,
        *,
        source_file: str | None,
        offset: int,
        limit: int,
    ) -> DecodedChunkPage:
        params: dict[str, Any] = {"offset": offset, "limit": limit}
        if source_file:
            params["source_file"] = source_file
        return stored_chunk_page_from_payload(
            await self._request("GET", "/api/v1/admin/chunks", params=params)
        )

    def _list_chunks_page_sync(
        self,
        *,
        source_file: str | None,
        offset: int,
        limit: int,
    ) -> DecodedChunkPage:
        params: dict[str, Any] = {"offset": offset, "limit": limit}
        if source_file:
            params["source_file"] = source_file
        return stored_chunk_page_from_payload(
            self._request_sync("GET", "/api/v1/admin/chunks", params=params)
        )

    async def read_chunks(
        self,
        *,
        source_file: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> tuple[StoredChunk, ...]:
        page_size = min(limit or 1000, 1000)
        current = max(0, offset)
        chunks: list[StoredChunk] = []
        while True:
            page = await self._list_chunks_page(
                source_file=source_file,
                offset=current,
                limit=page_size,
            )
            items = list(page.items)
            chunks.extend(items)
            if limit is not None and len(chunks) >= limit:
                return tuple(chunks[:limit])
            if not page.has_more or not items:
                return tuple(chunks)
            current += len(items)

    def read_chunks_sync(
        self,
        *,
        source_file: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> tuple[StoredChunk, ...]:
        page_size = min(limit or 1000, 1000)
        current = max(0, offset)
        chunks: list[StoredChunk] = []
        while True:
            page = self._list_chunks_page_sync(
                source_file=source_file,
                offset=current,
                limit=page_size,
            )
            items = list(page.items)
            chunks.extend(items)
            if limit is not None and len(chunks) >= limit:
                return tuple(chunks[:limit])
            if not page.has_more or not items:
                return tuple(chunks)
            current += len(items)

class HttpIngestionService(_KnowledgeHttpTransport):
    """直接实现建库公共契约的Knowledge HTTP客户端。"""

    async def ingest(self, relative_path: str) -> IngestionReport:
        request = _validated_request(IngestionRequest, relative_path=relative_path)
        payload = await self._request(
            "POST",
            "/api/v1/ingestions",
            json=request.model_dump(mode="json"),
        )
        return ingestion_report_from_payload(
            payload,
            fallback_data_dir=request.relative_path,
        )

    def ingest_sync(self, relative_path: str) -> IngestionReport:
        request = _validated_request(IngestionRequest, relative_path=relative_path)
        payload = self._request_sync(
            "POST",
            "/api/v1/ingestions",
            json=request.model_dump(mode="json"),
        )
        return ingestion_report_from_payload(
            payload,
            fallback_data_dir=request.relative_path,
        )


def create_rag_service(config: KnowledgeClientSettings) -> HttpRagService:
    return HttpRagService(
        base_url=config.base_url,
        api_key=config.api_key,
        timeout=config.timeout,
    )


def create_ingestion_service(
    config: KnowledgeClientSettings,
) -> HttpIngestionService:
    return HttpIngestionService(
        base_url=config.base_url,
        api_key=config.api_key,
        timeout=config.timeout,
    )


def create_configured_rag_service(
    environ: Mapping[str, str] | None = None,
) -> RagService:
    return create_rag_service(load_client_settings(environ))


def create_configured_ingestion_service(
    environ: Mapping[str, str] | None = None,
) -> IngestionService:
    return create_ingestion_service(load_client_settings(environ))


__all__ = [
    "HttpIngestionService",
    "HttpRagService",
    "KnowledgeClientSettings",
    "create_configured_ingestion_service",
    "create_configured_rag_service",
    "create_ingestion_service",
    "create_rag_service",
    "load_client_settings",
]
