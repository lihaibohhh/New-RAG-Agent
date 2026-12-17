"""文档解析分派、来源标识和入库文档转换。"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
import logging
from pathlib import Path
import time
from typing import Any

from knowledge.contracts import ChunkMetadata, KnowledgeDocument, SourceReference
from knowledge.ingestion.contracts import ParseRequest, ParseResult
from knowledge.ingestion.document_processing import (
    DocumentParseResult,
    DocumentProcessor,
    JsonDocumentStore,
    ParsedDocument,
    to_parse_result,
)
from knowledge.ingestion.quality import (
    PdfQualityError, apply_quality_decisions, assess_document_quality, assess_processing_quality,
)
from knowledge.ingestion.document_processing.navigation import navigation_only
from knowledge.ingestion.document_processing.noise import noise_only
from knowledge.ingestion.document_processing.figure_policy import annotate_figure_noise, figure_policy_audit


PDF_EXTENSIONS = {".pdf"}
logger = logging.getLogger(__name__)
BASIC_EXTENSIONS = {".docx", ".txt", ".md", ".markdown", ".py"}
TABLE_EXTENSIONS = {".csv", ".xlsx", ".xls"}
SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | BASIC_EXTENSIONS | TABLE_EXTENSIONS


class UnsupportedDocumentError(ValueError):
    """文件格式不属于当前知识库建库范围。"""


class DocumentParsingService:
    """按文件类型分派到 PDF 或其他文档解析器。"""

    def __init__(
        self, *, pdf_parser: Any, other_parser: Any,
        document_store: JsonDocumentStore, processor: DocumentProcessor,
        figure_enricher: Callable[[ParsedDocument, JsonDocumentStore], Awaitable[ParsedDocument]] | None = None,
        context_enricher: Callable[[ParsedDocument, JsonDocumentStore], Awaitable[ParsedDocument]] | None = None,
    ) -> None:
        self._pdf_parser = pdf_parser
        self._other_parser = other_parser
        self._document_store = document_store
        self._processor = processor
        self._figure_enricher = figure_enricher
        self._context_enricher = context_enricher

    async def parse(self, request: ParseRequest) -> ParseResult:
        normalized = request.normalized()
        extension = Path(normalized.file_path).suffix.lower()
        if extension in PDF_EXTENSIONS:
            started = time.perf_counter()
            routed = await self._pdf_parser.parse_document(
                normalized, store=self._document_store
            )
            try:
                result = await self._finish_pdf(routed)
            except Exception as exc:
                try:
                    audit = await asyncio.to_thread(
                        self._document_store.load_quality_audit, routed.document.document_id
                    )
                    audit.update(status="rejected", failure_stage="processing", error_type=type(exc).__name__,
                                 source_file=routed.document.source_file)
                    await asyncio.to_thread(
                        self._document_store.save_quality_audit, routed.document.document_id, audit
                    )
                except Exception as audit_error:
                    logger.warning("无法保存失败审计：%s", type(audit_error).__name__)
                raise
            return annotate_pdf_adjacency(replace(
                result,
                processing_time=time.perf_counter() - started,
                ocr_policy=routed.ocr_policy,
                route_reasons=routed.route_reasons,
            ))
        if normalized.parser_hint == "docling":
            raise UnsupportedDocumentError("Docling 显式路由当前只支持 PDF 文件")

        local_request = replace(
            normalized,
            parser_hint="local",
            ocr_policy="disabled",
        )
        if extension in BASIC_EXTENSIONS or extension in TABLE_EXTENSIONS:
            return await self._other_parser.parse(local_request)
        supported = "、".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedDocumentError(
            f"暂不支持的文件类型：{extension or '<无后缀>'}；支持：{supported}"
        )

    async def _finish_pdf(self, routed: DocumentParseResult) -> ParseResult:
        # 先保存原始结果；后续Token计数或处理失败仍能回查解析证据。
        document = replace(routed.document, warnings=routed.warnings)
        await asyncio.to_thread(self._document_store.save, document)
        raw_quality = await asyncio.to_thread(assess_document_quality, document, self._document_store)
        document = apply_quality_decisions(document, raw_quality)
        document = annotate_figure_noise(document)
        if raw_quality.accepted and self._context_enricher is not None:
            contextual = await self._context_enricher(document, self._document_store)
            if (contextual.document_id != document.document_id or contextual.source_file != document.source_file
                    or contextual.source_pdf != document.source_pdf):
                raise PdfQualityError("图文关联改变了文档来源，拒绝入库")
            document = contextual
        if raw_quality.accepted and self._figure_enricher is not None:
            enriched = await self._figure_enricher(document, self._document_store)
            if (enriched.document_id != document.document_id
                    or enriched.source_file != document.source_file or enriched.source_pdf != document.source_pdf):
                raise PdfQualityError("视觉增强改变了文档来源，拒绝入库")
            document = enriched
        # 决策先持久化，后续处理失败也不能让回取绕过隔离。
        await asyncio.to_thread(self._document_store.save, document)
        processed = await asyncio.to_thread(self._processor.process, document)
        if processed.document.document_id != document.document_id:
            raise PdfQualityError("处理层改变了文档身份，拒绝入库")
        raw_quality = await asyncio.to_thread(assess_document_quality, processed.document, self._document_store)
        processed = replace(processed, document=apply_quality_decisions(processed.document, raw_quality))
        processed_quality = assess_processing_quality(processed)
        audit = await asyncio.to_thread(self._document_store.load_quality_audit, document.document_id)
        accepted = raw_quality.accepted and processed_quality.accepted
        skip_reason = ("navigation_only" if navigation_only(processed.document)
                       else ("noise_only" if noise_only(processed.document) else None))
        skipped = accepted and not processed.units and skip_reason is not None
        audit.update(
            figure_selection=figure_policy_audit(processed.document),
            status="skipped" if skipped else (raw_quality.status if accepted else "rejected"),
            skip_reason=skip_reason if skipped else None,
            source_file=document.source_file,
            final_document_quality=raw_quality.to_dict(),
            final_processing_quality=processed_quality.to_dict(),
            quality_summary={"excluded_blocks": len(raw_quality.excluded_block_ids),
                             "uncertain_blocks": len(raw_quality.uncertain_block_ids)},
        )
        await asyncio.to_thread(self._document_store.save_quality_audit, document.document_id, audit)
        if not accepted:
            raise PdfQualityError("未通过最终统一入库门槛；证据已保存，不生成入库Chunk")
        if processed.document is not document:
            await asyncio.to_thread(self._document_store.save, processed.document)
        result = to_parse_result(processed)
        chunks = tuple(replace(chunk, metadata={
            **chunk.metadata, "document_quality_state": raw_quality.status,
            "document_excluded_blocks": len(raw_quality.excluded_block_ids),
            "document_uncertain_blocks": len(raw_quality.uncertain_block_ids),
        }) for chunk in result.chunks)
        findings = tuple(f"quality:{f.code}:{f.block_id or 'document'}" for f in raw_quality.findings)
        return replace(result, chunks=chunks, warnings=result.warnings + findings,
                       skip_reason=skip_reason if skipped else None)


def source_identity(file_path: str, source_root: str | None) -> tuple[str, str | None]:
    """返回稳定的相对来源名和可选行业目录。"""
    path = Path(file_path).resolve()
    relative = Path(path.name)
    if source_root:
        try:
            relative = path.relative_to(Path(source_root).resolve())
        except ValueError:
            pass

    source_file = relative.as_posix()
    industry = relative.parts[0] if len(relative.parts) > 1 else None
    return source_file, industry


def _scalar_metadata(metadata: dict[str, Any]) -> dict[str, bool | int | float | str]:
    """过滤为 Chroma 可接受的标量。"""
    return {
        str(key): value
        for key, value in metadata.items()
        if isinstance(value, (bool, int, float, str))
    }


def annotate_pdf_adjacency(result: ParseResult) -> ParseResult:
    """校验PDF片段身份并保留Block级邻接，不再生成旧Chunk级关系。"""
    identifiers = [chunk.chunk_id for chunk in result.chunks]
    if any(not value.strip() for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("PDF Chunk ID 必须非空且唯一")
    if any(chunk.source_file != result.source_file for chunk in result.chunks):
        raise ValueError("PDF Chunk 来源必须与解析结果一致")

    chunks = []
    for index, chunk in enumerate(result.chunks):
        metadata = dict(chunk.metadata)
        metadata["sequence_index"] = index
        if metadata.get("adjacency_version") != 3:
            # 不再依据剩余Chunk猜测邻接；只有完整Block序列生成的关系有效。
            metadata.pop("previous_chunk_id", None)
            metadata.pop("next_chunk_id", None)
            metadata.pop("adjacent_table_block_ids_json", None)
        chunks.append(replace(chunk, metadata=metadata))
    return replace(result, chunks=tuple(chunks))


def parse_result_to_documents(
    result: ParseResult,
    *,
    original_path: str,
) -> list[KnowledgeDocument]:
    """把解析结果转换为可入库的公共知识文档。"""
    if Path(original_path).suffix.lower() in PDF_EXTENSIONS:
        result = annotate_pdf_adjacency(result)
    documents: list[KnowledgeDocument] = []
    for chunk in result.chunks:
        parser_metadata = ChunkMetadata.from_mapping(_scalar_metadata(chunk.metadata))
        extra = dict(parser_metadata.extra)
        extra["parser"] = chunk.parser_name
        if chunk.headings:
            extra["headings"] = " > ".join(chunk.headings)
        if result.ocr_policy is not None:
            extra["ocr_policy"] = result.ocr_policy
        if result.route_reasons:
            extra["route_reasons"] = "；".join(result.route_reasons)
        metadata = ChunkMetadata(
            source=SourceReference(
                source_file=chunk.source_file,
                source_path=original_path,
                source_page=chunk.source_page,
                source_pages=chunk.source_pages,
            ),
            chunk_id=chunk.chunk_id,
            doc_type=chunk.doc_type,
            industry=parser_metadata.industry,
            retrieval_score=parser_metadata.retrieval_score,
            extra=extra,
        )
        documents.append(
            KnowledgeDocument(
                content=chunk.content,
                metadata=metadata,
                document_id=chunk.chunk_id,
            )
        )
    return documents


__all__ = [
    "DocumentParsingService",
    "SUPPORTED_EXTENSIONS",
    "UnsupportedDocumentError",
    "annotate_pdf_adjacency",
    "parse_result_to_documents",
    "source_identity",
]
