"""唯一持有本地 Chroma 的 Knowledge Service 应用。"""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from typing import Any, Callable

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, status

from knowledge.contracts import ConversionRequestError, KnowledgeNotReadyError, KnowledgeValidationError, normalize_chunk_ids
from knowledge.runtime import KnowledgeServices, create_docling_conversion, create_knowledge_services
from knowledge.services import IngestionService, RagService
from knowledge.settings import DoclingConversionSettings, KnowledgeServiceSettings, KnowledgeSettings
from knowledge.transport import (
    PageContentRequest,
    page_content_to_payload,
    ConversionReadyPayload,
    ConversionResultPayload,
    ConversionTaskPayload,
    EvaluationSearchRequest,
    IngestionRequest,
    InvalidateRequest,
    SearchRequest,
    TableEvidenceRequest,
    PageEvidenceRequest,
    page_evidence_to_payload,
    figure_evidence_to_payload,
    table_evidence_to_payload,
    WarmupRequest,
    evaluation_result_to_payload,
    health_status_to_payload,
    ingestion_report_to_payload,
    retrieval_result_to_payload,
    stored_chunk_page_to_payload,
    warmup_response_to_payload,
)


logger = logging.getLogger(__name__)


RuntimeFactory = Callable[[], Any]


def create_knowledge_settings() -> KnowledgeSettings:
    return KnowledgeSettings.from_env()


def create_knowledge_services_from_env() -> KnowledgeServices:
    return create_knowledge_services(create_knowledge_settings())


def _resolve_ingestion_path(root: Path, relative_path: str) -> Path:
    requested = Path(relative_path)
    if requested.is_absolute() or PureWindowsPath(relative_path).is_absolute():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="relative_path 必须是服务端语料根目录下的相对路径",
        )
    resolved_root = root.resolve()
    resolved = (resolved_root / requested).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="relative_path 不能越过服务端语料根目录",
        ) from exc
    return resolved


def create_app(
    *,
    runtime_factory: RuntimeFactory = create_knowledge_services_from_env,
    service_settings: KnowledgeServiceSettings | None = None,
) -> FastAPI:
    """创建可注入测试 Runtime 的 Knowledge Service。"""
    configured = service_settings or KnowledgeSettings.from_env().service

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = runtime_factory()
        app.state.knowledge_services = runtime
        app.state.rag_service = runtime.rag
        app.state.ingestion_service = runtime.ingestion
        app.state.knowledge_settings = configured
        if configured.require_api_key and not configured.api_key:
            await runtime.close()
            raise RuntimeError(
                "KNOWLEDGE_SERVICE_REQUIRE_API_KEY=true，"
                "但 KNOWLEDGE_SERVICE_API_KEY 未配置"
            )
        if not configured.api_key:
            logger.warning(
                "[KnowledgeService] KNOWLEDGE_SERVICE_API_KEY 未配置；"
                "管理与检索接口当前未启用鉴权"
            )
        if configured.warmup_on_start:
            await runtime.rag.start_warmup(force=False)
        try:
            yield
        finally:
            await runtime.close()

    app = FastAPI(
        title="Financial Knowledge Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    def rag_service(request: Request) -> RagService:
        return request.app.state.rag_service

    def ingestion_service(request: Request) -> IngestionService:
        return request.app.state.ingestion_service

    def require_api_key(
        request: Request,
        supplied: str | None = Header(
            default=None,
            alias="X-Knowledge-Service-Key",
        ),
    ) -> None:
        expected = request.app.state.knowledge_settings.api_key
        if expected and not hmac.compare_digest(supplied or "", expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Knowledge Service API key 无效",
            )

    protected = [Depends(require_api_key)]

    @app.exception_handler(KnowledgeValidationError)
    async def rag_validation_error(
        _request: Request,
        exc: KnowledgeValidationError,
    ) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/api/v1/health/live", tags=["system"])
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.exception_handler(KnowledgeNotReadyError)
    async def not_ready(_request: Request, exc: KnowledgeNotReadyError) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/api/v1/health/ready", tags=["system"])
    async def ready(request: Request) -> dict[str, Any]:
        try:
            health = await rag_service(request).health()
        except Exception as exc:
            logger.exception("[KnowledgeService] readiness 检查失败")
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=503, content={
                "ready": False,
                "state": "knowledge_base_error",
                "error_type": type(exc).__name__,
            })
        knowledge = dict(health.details.get("knowledge_base") or {})
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=200 if health.ready else 503, content={
            "ready": health.ready,
            "state": health.state,
            "chunk_count": knowledge.get("chunk_count"),
        })

    @app.post(
        "/api/v1/retrieval/search",
        dependencies=protected,
        tags=["retrieval"],
    )
    async def search(body: SearchRequest, request: Request) -> dict[str, Any]:
        result = await rag_service(request).search(
            body.query,
            top_k=body.top_k,
            filters=body.filters,
            use_query_cache=body.use_query_cache,
            retrieval_mode=body.retrieval_mode,
            **({"scope": body.scope} if body.scope is not None else {}),
        )
        return retrieval_result_to_payload(result)

    @app.post(
        "/api/v1/evaluation/retrieval/trace",
        dependencies=protected,
        tags=["evaluation"],
    )
    async def evaluation_retrieval_trace(
        body: EvaluationSearchRequest,
        request: Request,
    ) -> dict[str, Any]:
        if not request.app.state.knowledge_settings.evaluation_api_enabled:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Evaluation retrieval API 未启用",
            )
        result = await rag_service(request).evaluation_search(
            body.query,
            top_k=body.top_k,
            filters=body.filters,
            retrieval_mode=body.retrieval_mode,
            **({"scope": body.scope} if body.scope is not None else {}),
        )
        return evaluation_result_to_payload(result)

    @app.get(
        "/api/v1/runtime/warmup",
        dependencies=protected,
        tags=["operations"],
    )
    async def warmup_status(request: Request) -> dict[str, Any]:
        return warmup_response_to_payload(
            await rag_service(request).get_warmup_status()
        )

    @app.post(
        "/api/v1/runtime/warmup",
        dependencies=protected,
        tags=["operations"],
    )
    async def warmup(body: WarmupRequest, request: Request) -> dict[str, Any]:
        if body.force:
            await rag_service(request).start_warmup(force=True)
        return warmup_response_to_payload(
            await rag_service(request).ensure_ready(body.wait_seconds)
        )

    @app.get(
        "/api/v1/admin/health",
        dependencies=protected,
        tags=["admin"],
    )
    async def admin_health(request: Request) -> dict[str, Any]:
        health = await rag_service(request).health()
        return health_status_to_payload(health)

    @app.post(
        "/api/v1/admin/cache/invalidate",
        dependencies=protected,
        tags=["admin"],
    )
    async def invalidate(
        body: InvalidateRequest,
        request: Request,
    ) -> dict[str, Any]:
        await rag_service(request).invalidate(body.knowledge_base_id)
        return {"status": "invalidated", "knowledge_base_id": body.knowledge_base_id}

    @app.get(
        "/api/v1/admin/chunks",
        dependencies=protected,
        tags=["admin"],
    )
    async def chunks(
        request: Request,
        source_file: str | None = None,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=1000),
        chunk_ids: list[str] | None = Query(default=None, max_length=100),
    ) -> dict[str, Any]:
        if chunk_ids is not None:
            if source_file is not None or offset:
                raise HTTPException(status_code=400, detail="按 ID 读取不能同时指定来源或分页偏移")
            identifiers = normalize_chunk_ids(chunk_ids)
            items = await rag_service(request).get_chunks_by_ids(identifiers)
            found = {item.chunk_id for item in items}
            return stored_chunk_page_to_payload(
                items, offset=0, limit=len(identifiers), has_more=False,
                missing_chunk_ids=[identifier for identifier in identifiers if identifier not in found],
            )
        items = await rag_service(request).read_chunks(
            source_file=source_file,
            offset=offset,
            limit=limit,
        )
        return stored_chunk_page_to_payload(
            items,
            offset=offset,
            limit=limit,
            has_more=len(items) == limit,
        )

    @app.post("/api/v1/page-content", dependencies=protected, tags=["retrieval"])
    async def page_content(body: PageContentRequest, request: Request) -> dict[str, Any]:
        return page_content_to_payload(await rag_service(request).read_page_evidence(
            body.anchor_chunk_id, offset=body.offset, max_chars=body.max_chars,
        ))

    @app.post("/api/v1/table-evidence", dependencies=protected, tags=["retrieval"])
    async def table_evidence(body: TableEvidenceRequest, request: Request) -> dict[str, Any]:
        values = body.model_dump()
        anchor = values.pop("anchor_chunk_id")
        items = await rag_service(request).read_table_evidence(anchor, **values)
        return table_evidence_to_payload(items)

    @app.post("/api/v1/page-evidence", dependencies=protected, tags=["retrieval"])
    async def page_evidence(body: PageEvidenceRequest, request: Request) -> dict[str,Any]:
        if body.figure_block_id is not None:
            raise KnowledgeValidationError("页内目录不接受figure_block_id")
        return page_evidence_to_payload(await rag_service(request).list_page_evidence(body.anchor_chunk_id))

    @app.post("/api/v1/figure-evidence", dependencies=protected, tags=["retrieval"])
    async def figure_evidence(body: PageEvidenceRequest, request: Request) -> dict[str,Any]:
        if body.figure_block_id is None:
            raise KnowledgeValidationError("读取图片必须指定figure_block_id")
        item=await rag_service(request).read_figure_evidence(body.anchor_chunk_id,body.figure_block_id)
        return figure_evidence_to_payload(item)

    @app.post(
        "/api/v1/ingestions",
        dependencies=protected,
        tags=["ingestion"],
    )
    async def ingest(body: IngestionRequest, request: Request) -> dict[str, Any]:
        root = request.app.state.knowledge_settings.ingestion_root
        data_path = _resolve_ingestion_path(root, body.relative_path)
        report = await ingestion_service(request).ingest(str(data_path))
        return ingestion_report_to_payload(report)

    return app


def create_docling_app(
    config: DoclingConversionSettings | None = None, *, runner: Any = None,
) -> FastAPI:
    """现有 Docling 容器的协议入口；所有转换和任务实现归建库模块。"""
    configured = config or DoclingConversionSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        conversion = create_docling_conversion(configured, runner=runner)
        await conversion.start()
        app.state.conversion = conversion
        app.state.work_root = conversion.work_root
        try:
            yield
        finally:
            await conversion.close()

    app = FastAPI(title="Knowledge ingestion PDF conversion", lifespan=lifespan)

    async def authorize(x_api_key: str = Header(default="")) -> None:
        if configured.api_key and not hmac.compare_digest(
            x_api_key.encode(), configured.api_key.encode(),
        ):
            raise HTTPException(401, "invalid_api_key")

    @app.exception_handler(ConversionRequestError)
    async def conversion_error(_request: Request, exc: ConversionRequestError):
        from fastapi.responses import JSONResponse

        codes = {"unknown_task": 404, "task_not_successful": 409,
                 "pdf_too_large": 413, "task_capacity_reached": 503}
        return JSONResponse(status_code=codes.get(exc.code, 422), content={"detail": exc.code})

    @app.get("/ready", dependencies=[Depends(authorize)], response_model=ConversionReadyPayload)
    async def ready():
        return {"status": "ready", "repair_mode": configured.mode, "worker_concurrency": 1}

    @app.post("/v1/convert/file/async", dependencies=[Depends(authorize)],
              response_model=ConversionTaskPayload, response_model_exclude_none=True)
    async def submit(
        request: Request, files: list[UploadFile] = File(...),
        do_ocr: bool = Form(True), force_ocr: bool = Form(False),
        table_mode: str = Form("fast"), document_timeout: int = Form(1800),
        do_picture_description: bool = Form(False), do_chart_extraction: bool = Form(False),
    ):
        try:
            if len(files) != 1:
                raise ConversionRequestError("one_pdf_required")
            return await request.app.state.conversion.submit(
                files[0].filename or "", files[0].read,
                ocr=do_ocr, force=force_ocr, timeout=document_timeout,
                table_mode=table_mode, picture_description=do_picture_description,
                chart_extraction=do_chart_extraction,
            )
        finally:
            for uploaded in files:
                await uploaded.close()

    @app.get("/v1/status/poll/{task_id}", dependencies=[Depends(authorize)],
             response_model=ConversionTaskPayload)
    async def status(task_id: str, request: Request):
        return await request.app.state.conversion.status(task_id)

    @app.get("/v1/result/{task_id}", dependencies=[Depends(authorize)],
             response_model=ConversionResultPayload, response_model_exclude_none=True)
    async def result(task_id: str, request: Request):
        return await request.app.state.conversion.result(task_id)

    return app


load_dotenv()
app = create_app()


__all__ = [
    "app",
    "create_app",
    "create_docling_app",
    "create_knowledge_services_from_env",
    "create_knowledge_settings",
]
