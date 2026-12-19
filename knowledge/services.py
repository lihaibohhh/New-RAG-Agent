"""Knowledge 包对应用和协议适配器暴露的两个业务服务契约。"""

from __future__ import annotations

from typing import Any, Protocol

from knowledge.contracts import (
    EvaluationRetrievalResult,
    IngestionReport,
    RagHealthStatus,
    RetrievalResult,
    StoredChunk,
    TableEvidence,
    PageEvidence,
    FigureEvidence,
    DocumentScope,
    PageContent,
)


class RagService(Protocol):
    async def read_page_evidence(self, anchor_chunk_id: str, *, offset: int = 0, max_chars: int = 4000) -> PageContent | None: ...

    async def list_page_evidence(self, anchor_chunk_id: str) -> tuple[PageEvidence, ...]: ...

    async def read_figure_evidence(self, anchor_chunk_id: str, figure_block_id: str) -> FigureEvidence | None: ...

    async def read_table_evidence(
        self, anchor_chunk_id: str, *, table_block_id: str | None = None,
        row_start: int = 0, row_end: int | None = None, max_chars: int = 4000,
        page_scope: bool = False, row_query: str = "",
    ) -> tuple[TableEvidence, ...]: ...

    async def get_chunks_by_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> tuple[StoredChunk, ...]: ...

    async def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        use_query_cache: bool = True,
        retrieval_mode: str = "hybrid",
        scope: DocumentScope | None = None,
    ) -> RetrievalResult: ...

    async def evaluation_search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        retrieval_mode: str = "hybrid",
        use_query_cache: bool = False,
        scope: DocumentScope | None = None,
    ) -> EvaluationRetrievalResult: ...

    async def start_warmup(self, force: bool = False) -> dict[str, Any]: ...

    async def get_warmup_status(self) -> dict[str, Any]: ...

    async def ensure_ready(
        self,
        wait_seconds: int | float = 20,
    ) -> dict[str, Any]: ...

    async def health(self) -> RagHealthStatus: ...

    async def invalidate(self, knowledge_base_id: str = "default") -> None: ...

    async def read_chunks(
        self,
        *,
        source_file: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> tuple[StoredChunk, ...]: ...

    def read_chunks_sync(
        self,
        *,
        source_file: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> tuple[StoredChunk, ...]: ...

    async def close(self) -> None: ...


class IngestionService(Protocol):
    async def ingest(self, path: str, /) -> IngestionReport: ...

    def ingest_sync(self, path: str, /) -> IngestionReport: ...

    async def close(self) -> None: ...


__all__ = ["IngestionService", "RagService"]
