"""Docling 复杂版式 PDF 解析路径及其服务预检。"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json

import httpx

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    DocumentValidationError,
    JsonDocumentStore,
    ParsedDocument,
)


_RUNNING_STATES = {"pending", "started", "running", "queued"}
_SUCCESS_STATES = {"success", "completed"}


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PdfSegment:
    """临时 PDF 分段及其在原文档中的页码范围。"""

    path: Path
    index: int
    page_start: int
    page_end: int

    @property
    def page_offset(self) -> int:
        return self.page_start - 1


class DoclingParserError(RuntimeError):
    """Docling 服务拒绝、失败或返回非法结果。"""


class DoclingServiceAdapter:
    """通过异步任务 API 调用独立 Docling Serve 服务。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        request_timeout: float = 120.0,
        task_timeout: float = 3600.0,
        poll_interval: float = 2.0,
        max_pages_per_task: int = 3,
        segment_retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if max_pages_per_task < 1:
            raise ValueError("max_pages_per_task 必须大于 0")
        if segment_retries < 0:
            raise ValueError("segment_retries 不能小于 0")
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._request_timeout = request_timeout
        self._task_timeout = task_timeout
        self._poll_interval = poll_interval
        self._max_pages_per_task = max_pages_per_task
        self._segment_retries = segment_retries
        self._transport = transport

    async def ensure_ready(self) -> None:
        """确认 Docling 已可接收任务；失败时给出统一、可操作的异常。"""
        headers = {"accept": "application/json"}
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=httpx.Timeout(min(self._request_timeout, 10.0)),
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = await client.get("/ready")
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DoclingParserError(
                f"Docling 健康检查失败：{type(exc).__name__}: {exc}"
            ) from exc

    async def parse_document(
        self, request: ParseRequest, *, store: JsonDocumentStore
    ) -> ParsedDocument:
        """原生结构化入口；保留分页/重试机制，不请求服务端分块。"""
        from .docling_document import adapt_docling_document

        normalized = request.normalized()
        path = Path(normalized.file_path)
        if not path.is_file():
            raise FileNotFoundError(f"待解析文件不存在：{path}")
        if path.suffix.lower() != ".pdf":
            raise DoclingParserError("Docling结构化入口只接收PDF")
        page_count = await self._read_page_count(path)
        source_bytes = await asyncio.to_thread(path.read_bytes)
        source_asset = await asyncio.to_thread(
            store.save_asset, source_bytes, media_type="application/pdf"
        )
        headers = {"accept": "application/json"}
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        directory = None
        try:
            if page_count is not None and page_count > self._max_pages_per_task:
                directory = Path(
                    await asyncio.to_thread(
                        tempfile.mkdtemp, prefix="knowledge_docling_native_"
                    )
                )
                segments = await asyncio.to_thread(
                    self._split_pdf, path, directory, self._max_pages_per_task
                )
            else:
                segments = (_PdfSegment(path, 1, 1, page_count or 1),)
            documents = []
            payloads = []
            async with httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=httpx.Timeout(self._request_timeout),
                transport=self._transport,
                trust_env=False,
            ) as client:
                for segment in segments:
                    for attempt in range(self._segment_retries + 1):
                        try:
                            logger.info(
                                "[DOCLING] 原生分段开始 segment=%s/%s pages=%s-%s attempt=%s/%s",
                                segment.index, len(segments), segment.page_start,
                                segment.page_end, attempt + 1, self._segment_retries + 1,
                            )
                            payload = await self._submit_native_and_collect(
                                client, segment.path, normalized
                            )
                            document = await asyncio.to_thread(
                                adapt_docling_document,
                                normalized,
                                payload,
                                store=store,
                                page_offset=segment.page_offset,
                                segment_id=f"segment_{segment.index:04d}",
                                source_asset=source_asset,
                            )
                            documents.append(document)
                            payloads.append(
                                {
                                    "segment": segment.index,
                                    "page_offset": segment.page_offset,
                                    "raw_parse_asset": asdict(document.raw_parse_asset),
                                }
                            )
                            logger.info(
                                "[DOCLING] 原生分段完成 segment=%s/%s blocks=%s",
                                segment.index, len(segments), len(document.blocks),
                            )
                            break
                        except (
                            DocumentValidationError,
                            DoclingParserError,
                            TimeoutError,
                            httpx.HTTPError,
                        ) as exc:
                            if attempt == self._segment_retries:
                                raise DoclingParserError(
                                    f"Docling原生分段{segment.index}解析失败：{exc}"
                                ) from exc
                            await self._wait_until_ready(client)
            merged = replace(
                documents[0],
                blocks=tuple(b for d in documents for b in d.blocks),
                warnings=tuple(w for d in documents for w in d.warnings),
            )
            raw = await asyncio.to_thread(
                store.save_asset,
                json.dumps(
                    {"segments": payloads}, ensure_ascii=False, allow_nan=False
                ).encode("utf-8"),
                media_type="application/json",
            )
            merged = replace(merged, raw_parse_asset=raw)
            merged.validate()
            await asyncio.to_thread(store.save, merged)
            return merged
        finally:
            if directory is not None:
                await asyncio.to_thread(shutil.rmtree, directory, True)

    async def _submit_native_and_collect(
        self, client: httpx.AsyncClient, path: Path, request: ParseRequest
    ) -> dict:
        data = await asyncio.to_thread(path.read_bytes)
        response = await client.post(
            "/v1/convert/file/async",
            files={"files": (path.name, data, "application/pdf")},
            data={
                "from_formats": "pdf",
                "to_formats": "json",
                "image_export_mode": "placeholder",
                "do_ocr": str(request.ocr_policy != "disabled").lower(),
                "force_ocr": str(request.ocr_policy == "force").lower(),
                "table_mode": "fast",
                "do_pdf_heading_hierarchy": "true",
                "do_picture_description": "false",
                "do_chart_extraction": "false",
                "document_timeout": str(int(self._task_timeout)),
            },
        )
        response.raise_for_status()
        task_id = str(response.json().get("task_id") or "")
        if not task_id:
            raise DoclingParserError("Docling原生转换未返回task_id")
        await self._wait_for_task(client, task_id)
        result = await client.get(f"/v1/result/{task_id}")
        result.raise_for_status()
        payload = result.json()
        if not isinstance(payload, dict):
            raise DoclingParserError("Docling原生转换结果格式无效")
        return payload

    async def _read_page_count(self, path: Path) -> int | None:
        """读取 PDF 页数；损坏文件仍交给 Docling 返回其原始错误。"""
        try:
            return await asyncio.to_thread(self._pdf_page_count, path)
        except Exception as exc:
            logger.warning("读取 PDF 页数失败，将整份交给 Docling：%s", exc)
            return None

    @staticmethod
    def _pdf_page_count(path: Path) -> int:
        import fitz

        with fitz.open(path) as document:
            return len(document)

    @staticmethod
    def _split_pdf(
        source_path: Path,
        target_dir: Path,
        pages_per_task: int,
    ) -> tuple[_PdfSegment, ...]:
        """在系统临时目录生成分页 PDF；调用方负责目录生命周期。"""
        import fitz

        segments: list[_PdfSegment] = []
        with fitz.open(source_path) as source:
            for index, start_index in enumerate(
                range(0, len(source), pages_per_task),
                start=1,
            ):
                end_index = min(start_index + pages_per_task, len(source))
                target_path = target_dir / (
                    f"segment_{index:04d}_pages_"
                    f"{start_index + 1:04d}_{end_index:04d}.pdf"
                )
                with fitz.open() as segment_document:
                    segment_document.insert_pdf(
                        source,
                        from_page=start_index,
                        to_page=end_index - 1,
                    )
                    segment_document.save(target_path)
                segments.append(
                    _PdfSegment(
                        path=target_path,
                        index=index,
                        page_start=start_index + 1,
                        page_end=end_index,
                    )
                )
        return tuple(segments)

    async def _wait_until_ready(self, client: httpx.AsyncClient) -> None:
        """任务失败后等待服务恢复，覆盖容器短暂重启的场景。"""
        deadline = asyncio.get_running_loop().time() + min(
            self._task_timeout,
            120.0,
        )
        last_error: Exception | None = None
        while asyncio.get_running_loop().time() < deadline:
            try:
                response = await client.get("/ready")
                response.raise_for_status()
                return
            except httpx.HTTPError as exc:
                last_error = exc
                await asyncio.sleep(self._poll_interval)
        raise DoclingParserError(
            f"Docling 重试前等待就绪超时：{last_error or 'unknown'}"
        )

    async def _wait_for_task(
        self,
        client: httpx.AsyncClient,
        task_id: str,
    ) -> None:
        deadline = asyncio.get_running_loop().time() + self._task_timeout
        while True:
            response = await client.get(f"/v1/status/poll/{task_id}")
            response.raise_for_status()
            status_payload = response.json()
            status = str(status_payload.get("task_status") or "").lower()
            if status in _SUCCESS_STATES:
                return
            if status not in _RUNNING_STATES:
                message = str(
                    status_payload.get("error_message")
                    or status_payload.get("failure")
                    or status
                    or "unknown"
                )
                raise DoclingParserError(f"Docling 任务失败：{message}")
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    f"Docling 任务超过 {self._task_timeout:g} 秒仍未完成"
                )
            await asyncio.sleep(self._poll_interval)

class DoclingPreflightAdapter:
    """在严格建库模式下确认 Docling 服务可用。"""

    def __init__(
        self,
        *,
        client: DoclingServiceAdapter,
        enabled: bool,
        strict_mode: bool,
    ) -> None:
        self._client = client
        self._enabled = enabled
        self._strict_mode = strict_mode

    def ensure_ready(self) -> None:
        if not self._enabled or not self._strict_mode:
            return
        try:
            asyncio.run(self._client.ensure_ready())
        except Exception as exc:
            raise RuntimeError(
                "Docling 严格建库预检失败；请确认 ingestion profile 已启动且健康"
            ) from exc


__all__ = ["DoclingPreflightAdapter", "DoclingServiceAdapter"]
