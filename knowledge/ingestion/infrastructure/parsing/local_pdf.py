"""本地PDF结构化解析适配器；检索分块由统一处理层负责。"""

from __future__ import annotations

import asyncio

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import JsonDocumentStore, ParsedDocument

from .local_document import load_structured_document


class LocalPdfParserAdapter:
    """在线程中提取原始文档，不加载Tokenizer或生成Chunk。"""

    async def parse_document(
        self, request: ParseRequest, *, store: JsonDocumentStore,
        precheck_tables: bool = False,
    ) -> ParsedDocument:
        return await asyncio.to_thread(
            load_structured_document, request.normalized(), store,
            precheck_tables=precheck_tables,
        )


__all__ = ["LocalPdfParserAdapter"]
