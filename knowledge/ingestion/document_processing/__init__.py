"""原始文档到检索单元的独立建库处理包；由外层注入解析器和Tokenizer。"""

from .bridge import to_parse_result
from .contracts import (
    AssetRef,
    BlockInfo,
    BlockRole,
    DocumentBlock,
    DocumentParseResult,
    DocumentValidationError,
    FigureBlock,
    OcrSpan,
    ParsedDocument,
    ProcessingIssue,
    ProcessingResult,
    RelatedContext,
    RetrievalUnit,
    SourceRegion,
    SourcePdfRef,
    TableBlock,
    TableCell,
    TextBlock,
)
from .processing import DocumentProcessor
from .storage import JsonDocumentStore

__all__ = [
    "AssetRef",
    "BlockInfo",
    "BlockRole",
    "DocumentBlock",
    "DocumentParseResult",
    "DocumentProcessor",
    "DocumentValidationError",
    "FigureBlock",
    "JsonDocumentStore",
    "OcrSpan",
    "ParsedDocument",
    "ProcessingIssue",
    "ProcessingResult",
    "RelatedContext",
    "RetrievalUnit",
    "SourceRegion",
    "SourcePdfRef",
    "TableBlock",
    "TableCell",
    "TextBlock",
    "to_parse_result",
]
