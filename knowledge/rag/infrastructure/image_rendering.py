"""按需图片生成：合并同图请求、有界子进程和可丢弃的 Redis 缓存。"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
from typing import Any

from knowledge.contracts import KnowledgeNotReadyError
from knowledge.foundation.pdf_images import PdfCropRef, verify_source
from knowledge.settings import ImageEvidenceSettings


logger = logging.getLogger(__name__)


def validate_image(raw: bytes, config: ImageEvidenceSettings) -> None:
    from PIL import Image

    if not raw or len(raw) > config.max_bytes:
        raise ValueError("图片超过大小上限")
    with Image.open(BytesIO(raw)) as image:
        if (image.format != "PNG" or image.width * image.height > config.max_pixels
                or max(image.size) > config.max_edge):
            raise ValueError("图片格式或像素无效")
        image.verify()


class ImageRenderService:
    """单个 Knowledge 进程内共享生成；不复用 PyMuPDF 对象或线程。"""

    def __init__(
        self, config: ImageEvidenceSettings, *, source_root: str | Path | None = None,
        redis_client: Any = None,
    ) -> None:
        self._config = config
        self._source_root = str(Path(source_root).resolve()) if source_root is not None else None
        self._redis = redis_client
        self._owns_redis = redis_client is None
        self._semaphore = asyncio.Semaphore(config.workers)
        self._pending: dict[str, asyncio.Task] = {}
        self._closed = False
        self._renderer_version = "pdf-crop-v1:" + version("PyMuPDF")

    def _client(self):
        if self._redis is None and self._config.cache_url:
            import redis.asyncio as redis

            self._redis = redis.from_url(
                self._config.cache_url, decode_responses=False, max_connections=8,
                socket_connect_timeout=.5, socket_timeout=.5,
            )
        return self._redis

    def cache_key(self, reference: PdfCropRef) -> str:
        profile = {k: getattr(self._config, k) for k in (
            "dpi", "max_edge", "max_pixels", "max_bytes",
        )}
        digest = hashlib.sha256(json.dumps(
            [reference.asset_id, self._renderer_version, profile], sort_keys=True,
        ).encode()).hexdigest()
        return f"pdf-image:v1:{digest}"

    async def render(self, reference: PdfCropRef) -> bytes:
        reference.validate()
        if self._closed:
            raise KnowledgeNotReadyError("图片渲染服务已关闭")
        key = self.cache_key(reference)
        task = self._pending.get(key)
        if task is None:
            if len(self._pending) >= self._config.max_pending:
                raise KnowledgeNotReadyError("图片渲染队列已满，请稍后重试")
            task = asyncio.create_task(self._produce(key, reference))
            self._pending[key] = task

            def finished(done: asyncio.Task) -> None:
                if self._pending.get(key) is done:
                    self._pending.pop(key, None)
                # 调用方断连后仍完成共享生成，回收未被读取的异常。
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _cached(self, key: str) -> bytes | None:
        client = self._client()
        if client is None:
            return None
        try:
            data = await asyncio.wait_for(client.get(key), timeout=.6)
            if data is None:
                return None
            if (not isinstance(data, bytes) or len(data) <= 32
                    or len(data) > self._config.max_bytes + 32
                    or hashlib.sha256(data[32:]).digest() != data[:32]):
                await asyncio.wait_for(client.delete(key), timeout=.6)
                return None
            await asyncio.to_thread(validate_image, data[32:], self._config)
            return data[32:]
        except Exception as exc:
            logger.warning("图片缓存读取失败 type=%s", type(exc).__name__)
            return None

    async def _produce(self, key: str, reference: PdfCropRef) -> bytes:
        # 即使命中Redis，也不能绕过源文件版本校验。
        await asyncio.to_thread(verify_source, reference, self._source_root)
        cached = await self._cached(key)
        if cached is not None:
            return cached
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._config.timeout)
        except asyncio.TimeoutError as exc:
            raise KnowledgeNotReadyError("图片渲染排队超时") from exc
        try:
            raw = await self._render(reference)
        finally:
            self._semaphore.release()
        await asyncio.to_thread(validate_image, raw, self._config)
        client = self._client()
        if client is not None:
            try:
                await asyncio.wait_for(client.set(
                    key, hashlib.sha256(raw).digest() + raw, ex=self._config.cache_ttl,
                ), timeout=.6)
            except Exception as exc:
                logger.warning("图片缓存写入失败 type=%s", type(exc).__name__)
        return raw

    async def _render(self, reference: PdfCropRef) -> bytes:
        payload = {
            "reference": asdict(reference), "source_root": self._source_root,
            **{k: getattr(self._config, k) for k in (
                "dpi", "max_edge", "max_pixels", "max_bytes",
            )},
        }
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-m", "knowledge.foundation.pdf_images",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(json.dumps(payload).encode()), timeout=self._config.timeout,
            )
            if process.returncode != 0:
                raise KnowledgeNotReadyError("PDF图片渲染失败，请检查来源和坐标")
            return stdout
        except asyncio.TimeoutError as exc:
            raise KnowledgeNotReadyError("PDF图片渲染超时") from exc
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.communicate()

    async def close(self) -> None:
        self._closed = True
        pending = list(self._pending.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if self._owns_redis and self._redis is not None:
            await self._redis.aclose()
