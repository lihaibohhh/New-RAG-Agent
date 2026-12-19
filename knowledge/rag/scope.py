"""共享范围解析：两路召回使用同一组ID，位置读取使用同一文档身份。"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from knowledge.contracts import DocumentScope, KnowledgeValidationError, StoredChunk
from knowledge.rag.contracts import ChunkReaderPort, ChunkStorePort


@dataclass(frozen=True)
class ResolvedScope:
    request: DocumentScope
    document_id: str
    source_file: str
    chunks: tuple[StoredChunk, ...]

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(chunk.chunk_id for chunk in self.chunks)


class ScopeResolver:
    def __init__(self, store: ChunkStorePort) -> None:
        self._store = store

    async def resolve(self, scope: DocumentScope) -> ResolvedScope:
        candidates = await asyncio.to_thread(self._store.scope_candidates, scope)
        identities = {(c.metadata.get("document_id"), c.metadata.source_file) for c in candidates}
        if len(identities) > 1:
            raise KnowledgeValidationError("文档定位不明确，请提供完整source_file或document_id")
        if not identities:
            raise KnowledgeValidationError("指定文档不存在或没有已入库的片段")
        document_id, source_file = next(iter(identities))
        if not document_id:
            raise KnowledgeValidationError("文档缺少父文档身份，无法执行范围定位")
        return ResolvedScope(scope, document_id, source_file, tuple(
            c for c in candidates
            if scope.includes_pages(c.metadata.source_pages or ((c.metadata.source_page,) if c.metadata.source_page else ()))
        ))

    async def anchor(self, scope: DocumentScope) -> StoredChunk:
        resolved = await self.resolve(scope)
        if scope.page_start is None or scope.page_end - scope.page_start >= 5:
            raise KnowledgeValidationError("位置读取须指定连续1至5个PDF物理页")
        return StoredChunk(
            chunk_id=scope.anchor_id(), content="", metadata={
                "document_id": resolved.document_id, "source_file": resolved.source_file,
                "source_pages": tuple(range(scope.page_start, scope.page_end + 1)),
                "page": scope.page_start, "doc_type": "text",
            },
        )


async def evidence_anchor(corpus: ChunkReaderPort, identifier: str, resolver: ScopeResolver | None) -> StoredChunk | None:
    if identifier.startswith("page_scope:"):
        if resolver is None:
            raise KnowledgeValidationError("当前服务未启用文档位置读取")
        return await resolver.anchor(DocumentScope.from_anchor(identifier))
    items = await corpus.get_chunks_by_ids([identifier])
    return items[0] if items else None
