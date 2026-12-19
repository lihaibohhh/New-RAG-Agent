"""知识库模块对外稳定的数据契约。"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import base64
import json


class KnowledgeValidationError(ValueError):
    """Knowledge Service 请求参数不符合公共契约。"""


class KnowledgeNotReadyError(RuntimeError):
    """知识语料尚未完成建库，不能读取不完整快照。"""


@dataclass(frozen=True)
class DocumentScope:
    """文档硬边界与主召回页范围；页码为1起始闭区间。"""

    document_id: str | None = None
    source_file: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    strict_pages: bool = False

    def __post_init__(self) -> None:
        for key in ("document_id", "source_file"):
            value = getattr(self, key)
            if value is not None:
                if not isinstance(value, str) or not value.strip() or len(value) > 500:
                    raise KnowledgeValidationError("文档定位必须为非空且不超过500字符的字符串")
                object.__setattr__(self, key, value.strip().replace("\\", "/"))
        if not self.document_id and not self.source_file:
            raise KnowledgeValidationError("范围查询必须提供document_id或source_file")
        if not isinstance(self.strict_pages, bool):
            raise KnowledgeValidationError("strict_pages必须为布尔值")
        for page in (self.page_start, self.page_end):
            if page is not None and (isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= 100000):
                raise KnowledgeValidationError("页码必须是1至100000的整数")
        if self.page_end is not None and self.page_start is None:
            raise KnowledgeValidationError("page_end必须同时提供page_start")
        if self.page_start is not None and self.page_end is None:
            object.__setattr__(self, "page_end", self.page_start)
        if self.page_start is not None and self.page_end < self.page_start:
            raise KnowledgeValidationError("page_end不能小于page_start")

    def includes_pages(self, pages: tuple[int, ...]) -> bool:
        if self.page_start is None:
            return True
        selected = [self.page_start <= page <= self.page_end for page in pages]
        return bool(selected) and (all(selected) if self.strict_pages else any(selected))

    def anchor_id(self) -> str:
        """位置锚点只携带逻辑定位，服务端仍查库校验文档身份。"""
        raw = json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":")).encode()
        value = "page_scope:" + base64.urlsafe_b64encode(raw).decode().rstrip("=")
        if len(value) > 1024:
            raise KnowledgeValidationError("文档定位过长，请改用document_id")
        return value

    @classmethod
    def from_anchor(cls, value: str) -> "DocumentScope":
        try:
            encoded = value.removeprefix("page_scope:")
            return cls(**json.loads(base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)))
        except (ValueError, TypeError, UnicodeError) as exc:
            raise KnowledgeValidationError("无效的位置锚点") from exc


class ConversionRequestError(KnowledgeValidationError):
    """PDF 转换请求失败；code 由协议层映射，不携带文档或供应商内容。"""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def normalize_chunk_ids(chunk_ids: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """限制一次原文批量读取，保留请求顺序并去重。"""
    if not isinstance(chunk_ids, (list, tuple)) or len(chunk_ids) > 100:
        raise KnowledgeValidationError("chunk_ids 必须为最多 100 个 ID 的列表")
    if any(not isinstance(value, str) or not value.strip() or len(value) > 1024 for value in chunk_ids):
        raise KnowledgeValidationError("Chunk ID 必须为非空且不超过 1024 字符的字符串")
    return tuple(dict.fromkeys(chunk_ids))


_CORE_METADATA_KEYS = frozenset(
    {
        "source",
        "source_path",
        "source_file",
        "page",
        "source_page",
        "source_pages",
        "chunk_id",
        "doc_type",
        "industry",
        "score",
        "retrieval_score",
    }
)


def _optional_text(value: Any) -> str | None:
    return None if value in (None, "") else str(value)


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _page_tuple(value: Any) -> tuple[int, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = (value,)
    pages: list[int] = []
    for item in values:
        page = _optional_int(item)
        if page is not None and page not in pages:
            pages.append(page)
    return tuple(pages)


@dataclass(frozen=True)
class SourceReference:
    """跨解析、存储和查询阶段传递的统一来源引用。"""

    source_file: str = ""
    source_path: str | None = None
    source_page: int | None = None
    source_pages: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_file", str(self.source_file or ""))
        object.__setattr__(self, "source_path", _optional_text(self.source_path))
        object.__setattr__(self, "source_page", _optional_int(self.source_page))
        object.__setattr__(self, "source_pages", _page_tuple(self.source_pages))

    def display_file(self, *, legacy_chunk_id: str | None = None) -> str:
        """返回稳定的展示来源；仅在读取旧索引时兼容历史 chunk_id。"""
        if self.source_file:
            return self.source_file.replace("\\", "/")
        if legacy_chunk_id:
            relative_name = legacy_chunk_id.split("::", 1)[0].strip()
            if relative_name:
                return relative_name.replace("\\", "/")
        if self.source_path:
            try:
                return Path(self.source_path).name.replace("\\", "/")
            except Exception:
                return self.source_path.replace("\\", "/")
        return ""


@dataclass(frozen=True)
class ChunkMetadata(Mapping[str, Any]):
    """类型化核心元数据，同时兼容现有 dict/Chroma 序列化格式。"""

    source: SourceReference = field(default_factory=SourceReference)
    chunk_id: str = ""
    doc_type: str | None = None
    industry: str | None = None
    retrieval_score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        source = self.source
        if not isinstance(source, SourceReference):
            raise TypeError("source 必须是 SourceReference")
        object.__setattr__(self, "chunk_id", str(self.chunk_id or ""))
        object.__setattr__(self, "doc_type", _optional_text(self.doc_type))
        object.__setattr__(self, "industry", _optional_text(self.industry))
        object.__setattr__(
            self,
            "retrieval_score",
            _optional_float(self.retrieval_score),
        )
        object.__setattr__(
            self,
            "extra",
            {
                str(key): value
                for key, value in dict(self.extra or {}).items()
                if str(key) not in _CORE_METADATA_KEYS
            },
        )

    @classmethod
    def from_mapping(
        cls,
        metadata: "ChunkMetadata | Mapping[str, Any] | None",
    ) -> "ChunkMetadata":
        if isinstance(metadata, cls):
            return metadata
        raw = dict(metadata or {})
        source_page = raw.get("source_page", raw.get("page"))
        retrieval_score = raw.get("retrieval_score", raw.get("score"))
        return cls(
            source=SourceReference(
                source_file=str(raw.get("source_file") or ""),
                source_path=_optional_text(
                    raw.get("source_path", raw.get("source"))
                ),
                source_page=_optional_int(source_page),
                source_pages=_page_tuple(raw.get("source_pages")),
            ),
            chunk_id=str(raw.get("chunk_id") or ""),
            doc_type=_optional_text(raw.get("doc_type")),
            industry=_optional_text(raw.get("industry")),
            retrieval_score=_optional_float(retrieval_score),
            extra={
                str(key): value
                for key, value in raw.items()
                if str(key) not in _CORE_METADATA_KEYS
            },
        )

    @property
    def source_file(self) -> str:
        return self.source.source_file

    @property
    def source_path(self) -> str | None:
        return self.source.source_path

    @property
    def source_page(self) -> int | None:
        return self.source.source_page

    @property
    def source_pages(self) -> tuple[int, ...]:
        return self.source.source_pages

    def resolved_source_file(self) -> str:
        return self.source.display_file(legacy_chunk_id=self.chunk_id)

    def to_dict(self) -> dict[str, Any]:
        """转换为兼容现有 Chroma、LangChain 和 Redis 的平铺结构。"""
        payload = dict(self.extra)
        if self.source_path is not None:
            payload["source"] = self.source_path
        if self.source_file:
            payload["source_file"] = self.source_file
        if self.source_page is not None:
            payload["page"] = self.source_page
        if self.source_pages:
            payload["source_pages"] = ",".join(
                str(page) for page in self.source_pages
            )
        if self.chunk_id:
            payload["chunk_id"] = self.chunk_id
        if self.doc_type is not None:
            payload["doc_type"] = self.doc_type
        if self.industry is not None:
            payload["industry"] = self.industry
        if self.retrieval_score is not None:
            payload["score"] = self.retrieval_score
        return payload

    def to_storage_dict(self) -> dict[str, bool | int | float | str]:
        """生成 Chroma 可接受的标量 metadata。"""
        return {
            key: value
            for key, value in self.to_dict().items()
            if isinstance(value, (bool, int, float, str))
        }

    def matches(self, filters: Mapping[str, Any] | None) -> bool:
        return not filters or all(
            self.get(key) == value for key, value in filters.items()
        )

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())


@dataclass(frozen=True, init=False)
class KnowledgeDocument:
    """跨建库与检索端口传递的中立文档。"""

    content: str
    metadata: ChunkMetadata
    document_id: str | None = None

    def __init__(
        self,
        content: str,
        metadata: ChunkMetadata | Mapping[str, Any] | None = None,
        document_id: str | None = None,
    ) -> None:
        object.__setattr__(self, "content", content)
        object.__setattr__(self, "metadata", ChunkMetadata.from_mapping(metadata))
        object.__setattr__(
            self,
            "document_id",
            _optional_text(document_id),
        )


@dataclass(frozen=True)
class RetrievedChunk:
    """与 LangChain、Chroma 解耦的检索结果片段。"""

    content: str
    source_file: str
    source_page: int | None
    chunk_id: str
    score: float | None = None
    doc_type: str | None = None
    industry: str | None = None
    source_pages: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_pages", _page_tuple(self.source_pages))

    def to_dict(self) -> dict[str, Any]:
        """转换为协议层可直接序列化的平铺结构。"""
        item: dict[str, Any] = {
            "content": self.content,
            "source": self.source_file,
            "page": self.source_page,
        }
        for key in ("chunk_id", "score", "doc_type", "industry"):
            value = getattr(self, key)
            if value not in (None, ""):
                item[key] = value
        if self.source_pages:
            item["source_pages"] = list(self.source_pages)
        return item


@dataclass(frozen=True, init=False)
class StoredChunk:
    """从知识库管理面读取的原始片段，不依赖 Chroma 返回结构。"""

    chunk_id: str
    content: str
    metadata: ChunkMetadata

    def __init__(
        self,
        chunk_id: str,
        content: str,
        metadata: ChunkMetadata | Mapping[str, Any] | None = None,
    ) -> None:
        object.__setattr__(self, "chunk_id", str(chunk_id or ""))
        object.__setattr__(self, "content", content)
        object.__setattr__(self, "metadata", ChunkMetadata.from_mapping(metadata))


@dataclass(frozen=True)
class RetrievalResult:
    """RAG 查询服务的统一返回值。"""

    query: str
    chunks: tuple[RetrievedChunk, ...] = ()
    stage: str = "unknown"
    cache_hit: bool = False
    candidates_count: int = 0
    reranked_count: int = 0
    top_score: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)
    cache_tier: Literal["exact", "semantic"] | None = None
    matched_query_id: str | None = None
    best_similarity: float | None = None

    @property
    def has_relevant_content(self) -> bool:
        return bool(self.chunks)

    def results(self) -> list[dict[str, Any]]:
        return [chunk.to_dict() for chunk in self.chunks]


@dataclass(frozen=True)
class PageEvidence:
    """命中页内可读取的图表目录，不携带图片或模型生成解释。"""

    block_id: str
    kind: str
    source_file: str
    source_pages: tuple[int, ...]
    title: str = ""
    quality_state: str = "usable"
    row_count: int | None = None
    column_count: int | None = None
    header_preview: str = ""
    row_label_preview: str = ""


@dataclass(frozen=True)
class PageContent:
    """原始解析页内容；图片仅列目录，正文以字符偏移续读。"""

    anchor_chunk_id: str
    source_file: str
    source_pages: tuple[int, ...]
    content: str
    catalog: tuple[PageEvidence, ...] = ()
    next_offset: int | None = None
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class FigureEvidence:
    """仅供适配器临时使用的原图证据，图片不得进入聊天状态。"""

    anchor_chunk_id: str
    document_id: str
    figure_block_id: str
    source_file: str
    source_pages: tuple[int, ...]
    asset_id: str
    sha256: str
    media_type: str
    image_base64: str = field(repr=False)
    context: str = ""
    quality_state: str = "uncertain"


@dataclass(frozen=True)
class TableEvidence:
    """按原始表格行组有界读取的证据；行范围为0起始、右开区间。"""

    evidence_id: str
    anchor_chunk_id: str
    document_id: str
    table_block_id: str
    source_file: str
    source_pages: tuple[int, ...]
    content: str
    row_start: int
    row_end: int
    total_rows: int
    truncated: bool
    next_row_start: int | None = None
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationCandidate:
    """评测阶段的轻量候选快照，不携带原始正文。"""

    rank: int
    chunk_id: str
    source_file: str
    source_page: int | None
    content_chars: int
    doc_type: str | None = None
    industry: str | None = None


@dataclass(frozen=True)
class EvaluationRetrievalResult:
    """专用评测检索结果；不进入 Agent/MCP 公共查询契约。"""

    query: str
    retrieval_mode: str
    chunks: tuple[RetrievedChunk, ...] = ()
    stages: dict[str, tuple[EvaluationCandidate, ...]] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    configuration: dict[str, Any] = field(default_factory=dict)
    degraded_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class IngestionReport:
    """建库服务的结构化执行结果。"""

    data_dir: str
    status: str
    files_discovered: int = 0
    files_selected: int = 0
    files_processed: int = 0
    files_skipped: int = 0
    chunks_written: int = 0
    cache_invalidated: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WarmupStatus:
    """RAG 重资源预热结果。"""

    ready: bool
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RagHealthStatus:
    """RAG 运行时的轻量健康快照。"""

    ready: bool
    state: str
    details: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "ChunkMetadata",
    "EvaluationCandidate",
    "EvaluationRetrievalResult",
    "IngestionReport",
    "KnowledgeDocument",
    "KnowledgeValidationError",
    "normalize_chunk_ids",
    "RagHealthStatus",
    "RetrievedChunk",
    "RetrievalResult",
    "SourceReference",
    "StoredChunk",
    "PageEvidence",
    "DocumentScope",
    "PageContent",
    "FigureEvidence",
    "TableEvidence",
    "WarmupStatus",
]
