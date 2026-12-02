"""文档解析分派、来源标识和入库文档转换。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from knowledge.contracts import ChunkMetadata, KnowledgeDocument, SourceReference
from knowledge.ingestion.contracts import ParseRequest, ParseResult, ParsedChunk


PDF_EXTENSIONS = {".pdf"}
BASIC_EXTENSIONS = {".docx", ".txt", ".md", ".markdown", ".py"}
TABLE_EXTENSIONS = {".csv", ".xlsx", ".xls"}
SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | BASIC_EXTENSIONS | TABLE_EXTENSIONS


class UnsupportedDocumentError(ValueError):
    """文件格式不属于当前知识库建库范围。"""


class DocumentParsingService:
    """按文件类型分派到 PDF 或其他文档解析器。"""

    def __init__(self, *, pdf_parser: Any, other_parser: Any) -> None:
        self._pdf_parser = pdf_parser
        self._other_parser = other_parser

    async def parse(self, request: ParseRequest) -> ParseResult:
        normalized = request.normalized()
        extension = Path(normalized.file_path).suffix.lower()
        if extension in PDF_EXTENSIONS:
            return annotate_pdf_adjacency(await self._pdf_parser.parse(normalized))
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
    """按最终阅读顺序连接直接相邻正文；非正文和不可靠边界断链。"""
    identifiers = [chunk.chunk_id for chunk in result.chunks]
    if any(not value.strip() for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("PDF Chunk ID 必须非空且唯一")
    if any(chunk.source_file != result.source_file for chunk in result.chunks):
        raise ValueError("PDF Chunk 来源必须与解析结果一致")

    def can_link(left: ParsedChunk, right: ParsedChunk) -> bool:
        if left.doc_type != "text" or right.doc_type != "text":
            return False
        if any(chunk.metadata.get("reading_order_reliable") is False for chunk in (left, right)):
            return False
        left_pages = left.source_pages or ((left.source_page,) if left.source_page else ())
        right_pages = right.source_pages or ((right.source_page,) if right.source_page else ())
        # 未知页码、缺页和倒序均不猜测连接；允许同页和连续页。
        return bool(
            left_pages and right_pages
            and min((*left_pages, *right_pages)) >= 1
            and 0 <= min(right_pages) - max(left_pages) <= 1
        )

    chunks = []
    for index, chunk in enumerate(result.chunks):
        metadata = dict(chunk.metadata)
        metadata.pop("previous_chunk_id", None)
        metadata.pop("next_chunk_id", None)
        metadata.update(sequence_index=index, adjacency_version=1)
        if index and can_link(result.chunks[index - 1], chunk):
            metadata["previous_chunk_id"] = result.chunks[index - 1].chunk_id
        if index + 1 < len(result.chunks) and can_link(chunk, result.chunks[index + 1]):
            metadata["next_chunk_id"] = result.chunks[index + 1].chunk_id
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
