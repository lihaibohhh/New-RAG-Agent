"""RAG 增量建库应用服务。"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any

from knowledge.contracts import IngestionReport, KnowledgeDocument
from knowledge.ingestion.contracts import ParseRequest
from knowledge.settings import IngestionBatchSettings
from knowledge.ingestion.parsing import (
    DocumentParsingService,
    SUPPORTED_EXTENSIONS,
    parse_result_to_documents,
)
from knowledge.ingestion.infrastructure.parsing.docling_pdf import (
    DoclingPreflightAdapter,
)
from knowledge.ingestion.infrastructure.storage import (
    CompositeVectorIndexWriter,
    JsonIngestionManifestAdapter,
)
from knowledge.ingestion.observability import configure_progress_logging, summarize_last_run


logger = logging.getLogger(__name__)


def _parse_one(
    args: tuple[str, str, str, DocumentParsingService],
) -> tuple[str, str, list[KnowledgeDocument], str | None, float, str | None]:
    """解析一个文件；保持模块顶层以兼容 Windows spawn。"""
    file_path, file_hash, source_root, parser = args
    configure_progress_logging()
    started = time.perf_counter()
    logger.info("[INGESTION] 开始解析 source=%s", Path(file_path).name)
    try:
        result = asyncio.run(
            parser.parse(
                ParseRequest(
                    file_path=file_path,
                    source_root=source_root,
                )
            )
        )
        for warning in result.warnings:
            logger.warning("[INGESTION] 解析诊断 source=%s: %s", result.source_file, warning)
        chunks = parse_result_to_documents(
            result,
            original_path=file_path,
        )
        if result.skip_reason and chunks:
            raise ValueError("主动跳过结果不能同时包含入库文档")
        return file_path, file_hash, chunks or [], None, time.perf_counter() - started, result.skip_reason
    except Exception as exc:
        return (
            file_path,
            file_hash,
            [],
            f"{type(exc).__name__}: {exc}",
            time.perf_counter() - started,
            None,
        )


def _file_hash(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _count_pdf_pages(path: Path) -> int:
    """轻量读取 PDF 页数，不触发正文解析。"""
    import fitz

    with fitz.open(path) as document:
        return document.page_count


class IngestionPipeline:
    """编排扫描、增量判定、解析、批处理、写库和缓存失效。"""

    def __init__(
        self,
        *,
        writer: CompositeVectorIndexWriter,
        manifest: JsonIngestionManifestAdapter,
        preflight: DoclingPreflightAdapter,
        document_parser: DocumentParsingService,
        index_changed: Any,
        config: IngestionBatchSettings | None = None,
    ) -> None:
        self._writer = writer
        self._manifest = manifest
        self._preflight = preflight
        self._document_parser = document_parser
        self._index_changed = index_changed
        self._config = config or IngestionBatchSettings()
        self._build_lock = threading.Lock()

    async def ingest(self, data_dir: str) -> IngestionReport:
        raw = await asyncio.to_thread(self._build_sync, data_dir)
        status = str(raw.get("status") or "completed")
        cache_invalidated = False
        if (status in {"completed", "partial"}
                and (int(raw.get("chunks_written") or 0) > 0 or raw.get("state_recovered"))):
            await self._index_changed.notify_index_changed()
            cache_invalidated = True

        known_keys = {
            "status",
            "data_dir",
            "files_discovered",
            "files_selected",
            "files_processed",
            "files_skipped",
            "chunks_written",
        }
        return IngestionReport(
            data_dir=str(raw.get("data_dir") or data_dir),
            status=status,
            files_discovered=int(raw.get("files_discovered") or 0),
            files_selected=int(raw.get("files_selected") or 0),
            files_processed=int(raw.get("files_processed") or 0),
            files_skipped=int(raw.get("files_skipped") or 0),
            chunks_written=int(raw.get("chunks_written") or 0),
            cache_invalidated=cache_invalidated,
            details={key: value for key, value in raw.items() if key not in known_keys},
        )

    def ingest_sync(self, data_dir: str) -> IngestionReport:
        """供 CLI/脚本使用；异步调用方应直接 await ingest()。"""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ingest(data_dir))
        raise RuntimeError(
            "事件循环已运行，请使用 await IngestionPipeline.ingest(...)。"
        )

    def _build_sync(self, data_dir: str) -> dict[str, Any]:
        configure_progress_logging()
        # Chroma/SQLite 是单写模型，指纹清单也需要与批次提交保持同一临界区。
        with self._build_lock:
            return self._build_locked(data_dir)

    def _build_locked(self, data_dir: str) -> dict[str, Any]:
        logger.info("[INGESTION] 开始扫描文档")
        data_path = Path(data_dir)
        if not data_path.exists():
            logger.error("[INGESTION] 数据目录不存在 path=%s", data_dir)
            return self._empty_result("missing_data_dir", data_dir)

        all_files = [
            path
            for path in data_path.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not all_files:
            logger.warning("[INGESTION] 数据目录没有支持的文件 path=%s", data_dir)
            return self._empty_result("no_supported_files", data_dir)

        hash_record = self._manifest.load()
        new_files: list[tuple[Path, str]] = []
        skipped_files: list[dict[str, object]] = []
        max_pdf_pages = self._config.max_pdf_pages
        for path in all_files:
            if path.suffix.lower() == ".pdf":
                try:
                    page_count = _count_pdf_pages(path)
                except Exception:
                    logger.warning(
                        "[INGESTION] PDF 页数检查失败，继续解析 path=%s",
                        path,
                        exc_info=True,
                    )
                else:
                    if page_count > max_pdf_pages:
                        reason = f"共 {page_count} 页，超过建库上限 {max_pdf_pages} 页"
                        skipped_files.append(
                            {
                                "source_file": str(path.relative_to(data_path)),
                                "pages": page_count,
                                "reason": reason,
                            }
                        )
                        continue

            fingerprint = _file_hash(path)
            if hash_record.get(str(path)) != fingerprint:
                new_files.append((path, fingerprint))

        logger.info(
            "[INGESTION] 扫描完成 total_files=%s pending_files=%s unchanged_files=%s excluded_files=%s",
            len(all_files), len(new_files), len(all_files) - len(new_files) - len(skipped_files), len(skipped_files),
        )
        if not new_files:
            logger.info("[INGESTION] 本次无需建库 pending_files=0")
            all_skipped = len(skipped_files) == len(all_files)
            recovered = False
            if not all_skipped:
                recovered = self._writer.complete_pending_ingestion(source_root=str(data_path.resolve()))
            return {
                "status": "no_eligible_files" if all_skipped else ("completed" if recovered else "up_to_date"),
                "state_recovered": recovered,
                "data_dir": str(data_dir),
                "files_discovered": len(all_files),
                "files_selected": 0,
                "files_processed": 0,
                "files_skipped": len(skipped_files),
                "chunks_written": 0,
                "skipped_files": skipped_files,
            }

        logger.info("[INGESTION] 开始检查解析服务")
        self._preflight.ensure_ready()
        # 写入器在write中惰性初始化，纯目录输入无需加载Embedding或创建索引。
        result = self._run_pipeline(
            data_path=data_path,
            data_dir=data_dir,
            all_files=all_files,
            new_files=new_files,
            skipped_files=skipped_files,
            hash_record=hash_record,
        )
        if result["status"] == "completed":
            summarize_last_run()
        return result

    def _run_pipeline(
        self,
        *,
        data_path: Path,
        data_dir: str,
        all_files: list[Path],
        new_files: list[tuple[Path, str]],
        skipped_files: list[dict[str, object]],
        hash_record: dict[str, str],
    ) -> dict[str, Any]:
        batch_size = self._config.batch_size
        workers = min(
            self._config.workers,
            cpu_count(),
            len(new_files),
        )
        fail_fast = self._config.fail_fast
        source_root = str(data_path.resolve())
        task_args = [
            (str(path), fingerprint, source_root, self._document_parser)
            for path, fingerprint in new_files
        ]

        buffer: list[tuple[str, str, list[KnowledgeDocument]]] = []
        total_written = 0
        batch_counter = 0
        files_done = 0
        files_succeeded = 0
        files_failed = 0
        files_empty = 0
        files_intentionally_skipped = 0
        quality_files: list[dict[str, object]] = []
        cpu_parse_total = 0.0
        writing_started = False

        def flush_batch(
            batch_chunks: list[KnowledgeDocument],
            completed_files: dict[str, str],
        ) -> None:
            nonlocal total_written, batch_counter, writing_started
            batch_counter += 1
            if not writing_started:
                self._writer.begin_ingestion(source_root=source_root)
                writing_started = True
            logger.info("[INGESTION] 建库批次开始 batch=%s chunks=%s", batch_counter, len(batch_chunks))
            self._writer.write(
                batch_chunks,
                batch_label=f"批次#{batch_counter}",
                global_offset=total_written,
            )
            hash_record.update(completed_files)
            self._manifest.save(hash_record)
            total_written += len(batch_chunks)
            logger.info(
                "[INGESTION] 建库批次完成 batch=%s total_chunks=%s",
                batch_counter,
                total_written,
            )

        wall_started = time.perf_counter()
        pool = None
        if workers == 1:
            parse_results = map(_parse_one, task_args)
        else:
            pool = Pool(processes=workers)
            parse_results = pool.imap_unordered(_parse_one, task_args)
        try:
            for file_path, file_hash, chunks, error, elapsed, skip_reason in parse_results:
                files_done += 1
                cpu_parse_total += elapsed
                if error:
                    files_failed += 1
                    logger.error(
                        "[INGESTION] 解析进度 %s/%s status=failed source=%s elapsed=%.1fs error=%s",
                        files_done, len(new_files), Path(file_path).name, elapsed, error,
                    )
                    if fail_fast:
                        raise RuntimeError(
                            f"严格建库因解析失败而停止：{Path(file_path).name}（{error}）"
                        )
                    continue
                if skip_reason:
                    files_intentionally_skipped += 1
                    skipped_files.append({
                        "source_file": str(Path(file_path).relative_to(data_path)),
                        "reason": skip_reason,
                    })
                    hash_record[file_path] = file_hash
                    self._manifest.save(hash_record)
                    logger.info("[INGESTION] 解析进度 %s/%s status=skipped source=%s reason=%s",
                                files_done, len(new_files), Path(file_path).name, skip_reason)
                    continue
                if not chunks:
                    files_empty += 1
                    logger.warning(
                        "[INGESTION] 解析进度 %s/%s status=empty source=%s elapsed=%.1fs",
                        files_done, len(new_files), Path(file_path).name, elapsed,
                    )
                    continue

                files_succeeded += 1
                quality_state = chunks[0].metadata.get("document_quality_state", "accepted")
                if quality_state in {"accepted_partial", "accepted_with_warnings"}:
                    quality_files.append({
                        "source_file": str(Path(file_path).relative_to(data_path)),
                        "status": quality_state,
                        "excluded_blocks": chunks[0].metadata.get("document_excluded_blocks", 0),
                        "uncertain_blocks": chunks[0].metadata.get("document_uncertain_blocks", 0),
                    })
                logger.info(
                    "[INGESTION] 解析进度 %s/%s status=%s source=%s chunks=%s elapsed=%.1fs",
                    files_done, len(new_files), quality_state if quality_state != "accepted" else "success",
                    Path(file_path).name, len(chunks), elapsed,
                )
                buffer.append((file_path, file_hash, chunks))
                buffer_chunk_count = sum(len(items) for _, _, items in buffer)
                while buffer_chunk_count >= batch_size:
                    batch_chunks: list[KnowledgeDocument] = []
                    remaining_buffer: list[
                        tuple[str, str, list[KnowledgeDocument]]
                    ] = []
                    completed_files: dict[str, str] = {}
                    taken = 0
                    for path, fingerprint, file_chunks in buffer:
                        if taken >= batch_size:
                            remaining_buffer.append((path, fingerprint, file_chunks))
                            continue
                        remaining = batch_size - taken
                        if len(file_chunks) <= remaining:
                            batch_chunks.extend(file_chunks)
                            taken += len(file_chunks)
                            completed_files[path] = fingerprint
                        else:
                            batch_chunks.extend(file_chunks[:remaining])
                            remaining_buffer.append(
                                (path, fingerprint, file_chunks[remaining:])
                            )
                            taken += remaining
                    buffer = remaining_buffer
                    buffer_chunk_count = sum(len(items) for _, _, items in buffer)
                    flush_batch(batch_chunks, completed_files)

            if buffer:
                tail_chunks = [chunk for _, _, chunks in buffer for chunk in chunks]
                tail_done = {path: fingerprint for path, fingerprint, _ in buffer}
                flush_batch(tail_chunks, tail_done)
            complete = files_failed == 0 and files_empty == 0
            recovered = False
            if writing_started:
                self._writer.finish_ingestion(success=complete)
            elif complete:
                recovered = self._writer.complete_pending_ingestion(source_root=source_root)
        except BaseException:
            logger.exception(
                "[INGESTION] 建库中止 processed=%s/%s succeeded=%s failed=%s empty=%s written_chunks=%s",
                files_done, len(new_files), files_succeeded, files_failed, files_empty, total_written,
            )
            if pool is not None:
                pool.terminate()
                pool.join()
            if writing_started:
                try:
                    self._writer.finish_ingestion(success=False)
                except Exception:
                    logger.exception("无法保存Chunk建库中断状态")
            raise
        else:
            if pool is not None:
                pool.close()
                pool.join()

        wall_elapsed = time.perf_counter() - wall_started
        logger.info(
            "[INGESTION] 建库流程结束 processed=%s/%s succeeded=%s failed=%s empty=%s written_chunks=%s elapsed=%.1fs",
            files_done, len(new_files), files_succeeded, files_failed, files_empty, total_written, wall_elapsed,
        )
        parallel_ratio = round(cpu_parse_total / wall_elapsed, 2) if wall_elapsed else 0
        logger.info(
            "[INGESTION] 解析完成 wall_seconds=%.2f cpu_seconds=%.2f workers=%s ratio=%s",
            wall_elapsed,
            cpu_parse_total,
            workers,
            parallel_ratio,
        )

        if total_written == 0 and files_intentionally_skipped != len(new_files):
            return {
                "status": "no_content",
                "data_dir": str(data_dir),
                "files_discovered": len(all_files),
                "files_selected": len(new_files),
                "files_processed": files_done,
                "files_skipped": len(skipped_files),
                "chunks_written": 0,
                "skipped_files": skipped_files,
                "intentionally_skipped": files_intentionally_skipped,
                "quality_files": quality_files,
            }
        return {
            "status": "completed" if complete else "partial",
            "data_dir": str(data_dir),
            "files_discovered": len(all_files),
            "files_selected": len(new_files),
            "files_processed": files_done,
            "files_skipped": len(skipped_files),
            "chunks_written": total_written,
            "skipped_files": skipped_files,
            "intentionally_skipped": files_intentionally_skipped,
            "quality_files": quality_files,
            "files_failed": files_failed,
            "files_empty": files_empty,
            "state_recovered": recovered,
        }

    @staticmethod
    def _empty_result(status: str, data_dir: str) -> dict[str, Any]:
        return {
            "status": status,
            "data_dir": str(data_dir),
            "files_discovered": 0,
            "files_selected": 0,
            "files_processed": 0,
            "files_skipped": 0,
            "chunks_written": 0,
        }


__all__ = ["IngestionPipeline"]
