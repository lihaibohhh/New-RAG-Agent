"""建库拥有的 Docling 任务生命周期；HTTP 层只负责协议映射。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Awaitable, Callable
import uuid

from knowledge.contracts import ConversionRequestError
from knowledge.settings import DoclingConversionSettings
from knowledge.ingestion.infrastructure.parsing.docling_converter import verify_versions


logger = logging.getLogger(__name__)
ConversionRunner = Callable[[Path, Path, bool, bool, int, str], Awaitable[None]]


@dataclass
class _Task:
    path: Path
    status: str = "pending"
    error: str | None = None
    finished: float | None = None
    future: asyncio.Task | None = None


async def _run_worker(
    source: Path, output: Path, ocr: bool, force: bool, timeout: int, mode: str,
    *, compile_torch_models: bool = False,
) -> None:
    environment = dict(
        os.environ,
        DOCLING_INFERENCE_COMPILE_TORCH_MODELS=str(compile_torch_models).lower(),
    )
    with (source.parent / "worker.log").open("wb") as logs:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m",
            "knowledge.ingestion.infrastructure.parsing.docling_worker",
            "--input", str(source), "--output", str(output),
            "--ocr", str(ocr).lower(), "--force-ocr", str(force).lower(),
            "--timeout", str(timeout), "--mode", mode,
            stdout=logs, stderr=logs, env=environment,
        )
        try:
            if await process.wait() != 0:
                raise RuntimeError("worker_failed")
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()


class DoclingConversion:
    """有限队列、串行模型进程；超时或关闭时取消任务并回收临时文件。"""

    def __init__(
        self, config: DoclingConversionSettings, *, runner: ConversionRunner | None = None,
    ) -> None:
        self.config = config
        self._execute: ConversionRunner = runner or partial(
            _run_worker, compile_torch_models=config.compile_torch_models,
        )
        self._verify_versions = runner is None
        self._tasks: dict[str, _Task] = {}
        self._lock = asyncio.Lock()
        self._temporary: tempfile.TemporaryDirectory | None = None

    @property
    def work_root(self) -> Path:
        if self._temporary is None:
            raise RuntimeError("Docling conversion is not started")
        return Path(self._temporary.name).resolve()

    async def start(self) -> None:
        if self._verify_versions:
            await asyncio.to_thread(verify_versions)
        self._temporary = tempfile.TemporaryDirectory(prefix="docling_ingestion_")

    async def close(self) -> None:
        pending = [t.future for t in self._tasks.values() if t.future and not t.future.done()]
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        if self._temporary is not None:
            await asyncio.to_thread(self._temporary.cleanup)
            self._temporary = None

    async def _prune(self) -> None:
        completed = sorted(
            ((key, task) for key, task in self._tasks.items() if task.finished is not None),
            key=lambda pair: pair[1].finished,
        )
        excess = max(0, len(completed) - 31)
        for index, (key, task) in enumerate(completed):
            if index >= excess and time.monotonic() - task.finished < self.config.retention_seconds:
                continue
            if task.path == self.work_root or not task.path.resolve().is_relative_to(self.work_root):
                raise RuntimeError("invalid_task_path")
            if self._tasks.pop(key, None) is not None:
                await asyncio.to_thread(shutil.rmtree, task.path)

    async def submit(
        self, filename: str, read: Callable[[int], Awaitable[bytes]], *,
        ocr: bool = True, force: bool = False, timeout: int = 1800,
        table_mode: str = "fast", picture_description: bool = False,
        chart_extraction: bool = False,
    ) -> dict:
        await self._prune()
        if not filename.lower().endswith(".pdf"):
            raise ConversionRequestError("one_pdf_required")
        if table_mode != "fast" or picture_description or chart_extraction or (force and not ocr):
            raise ConversionRequestError("unsupported_options")
        if not 1 <= timeout <= self.config.max_task_seconds:
            raise ConversionRequestError("invalid_document_timeout")
        # 在首次上传 await 前预留名额，避免并发请求绕过容量限制。
        if sum(t.finished is None for t in self._tasks.values()) >= self.config.max_tasks:
            raise ConversionRequestError("task_capacity_reached")
        identifier = uuid.uuid4().hex
        directory = self.work_root / identifier
        directory.mkdir()
        task = _Task(directory)
        self._tasks[identifier] = task
        try:
            total, signature = 0, b""
            with (directory / "input.pdf").open("wb") as stream:
                while block := await read(1024 * 1024):
                    signature = (signature + block)[:5]
                    total += len(block)
                    if total > self.config.max_upload_bytes:
                        raise ConversionRequestError("pdf_too_large")
                    await asyncio.to_thread(stream.write, block)
            if signature != b"%PDF-":
                raise ConversionRequestError("invalid_pdf_signature")
            task.future = asyncio.create_task(self._perform(task, ocr, force, timeout))
            return {"task_id": identifier, "task_status": "pending"}
        except BaseException:
            self._tasks.pop(identifier, None)
            await asyncio.to_thread(shutil.rmtree, directory)
            raise

    async def _perform(self, task: _Task, ocr: bool, force: bool, timeout: int) -> None:
        async def operation() -> None:
            async with self._lock:
                task.status = "running"
                await self._execute(
                    task.path / "input.pdf", task.path / "result.json",
                    ocr, force, timeout, self.config.mode,
                )

        try:
            await asyncio.wait_for(operation(), timeout=timeout)
            data = await asyncio.to_thread(self._load_result, task)
            if (data.get("status") != "success" or "document" not in data
                    or "repair_audit" not in data):
                raise ValueError("invalid_worker_result")
            task.status = "success"
        except asyncio.CancelledError:
            task.status, task.error = "failure", "cancelled"
            raise
        except Exception as exc:
            task.status, task.error = "failure", type(exc).__name__
            logger.warning("Docling转换失败 type=%s", type(exc).__name__)
        finally:
            task.finished = time.monotonic()

    @staticmethod
    def _load_result(task: _Task) -> dict:
        return json.loads((task.path / "result.json").read_text(encoding="utf-8"))

    async def status(self, identifier: str) -> dict:
        await self._prune()
        task = self._tasks.get(identifier)
        if task is None:
            raise ConversionRequestError("unknown_task")
        return {"task_id": identifier, "task_status": task.status, "error_message": task.error}

    async def result(self, identifier: str) -> dict:
        await self._prune()
        task = self._tasks.get(identifier)
        if task is None:
            raise ConversionRequestError("unknown_task")
        if task.status != "success":
            raise ConversionRequestError("task_not_successful")
        return await asyncio.to_thread(self._load_result, task)
