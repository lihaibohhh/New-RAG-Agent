"""规范文档、应用显式上下文关联，并生成有Token预算的检索单元。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
import hashlib
import json

from .contracts import (
    DocumentBlock,
    DocumentValidationError,
    FigureBlock,
    ParsedDocument,
    ProcessingIssue,
    ProcessingResult,
    RelatedContext,
    RetrievalUnit,
    TableBlock,
    TableCell,
    TextBlock,
    UnitPurpose,
)


class DocumentProcessor:
    """无模型依赖；Token计数器由调用方按实际Embedding tokenizer注入。"""

    def __init__(
        self,
        *,
        count_tokens: Callable[[str], int],
        max_tokens: int = 448,
        context_max_tokens: int | None = None,
    ) -> None:
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens必须是正整数")
        context_limit = (
            min(96, max_tokens // 4)
            if context_max_tokens is None
            else context_max_tokens
        )
        if (
            isinstance(context_limit, bool)
            or not isinstance(context_limit, int)
            or not 0 <= context_limit < max_tokens
        ):
            raise ValueError("context_max_tokens必须非负且小于max_tokens")
        self._counter = count_tokens
        self._limit = max_tokens
        self._context_limit = context_limit

    def process(
        self,
        document: ParsedDocument,
        *,
        contexts: Mapping[str, RelatedContext] | None = None,
    ) -> ProcessingResult:
        """只应用显式引用，不推断邻近关系、表头、金额单位或续表。"""
        document.validate()
        if contexts:
            eligible = {
                b.info.block_id
                for b in document.blocks
                if isinstance(b, (TableBlock, FigureBlock))
            }
            if not set(contexts).issubset(eligible):
                raise DocumentValidationError("上下文只能关联到本文档已有的图表块")
            blocks = []
            for block in document.blocks:
                link = contexts.get(block.info.block_id)
                if link is not None:
                    previous = block.context
                    link = RelatedContext(
                        tuple(dict.fromkeys((*previous.text_ids, *link.text_ids))),
                        tuple(dict.fromkeys((*previous.title_ids, *link.title_ids))),
                    )
                    block = replace(block, context=link)
                blocks.append(block)
            document = replace(document, blocks=tuple(blocks))
            document.validate()
        return _Builder(self).build(document)

    def _tokens(self, text: str) -> int:
        result = self._counter(text)
        if isinstance(result, bool) or not isinstance(result, int) or result < 0:
            raise ValueError("Token计数器必须返回非负整数")
        return result

    def _split(self, text: str, limit: int) -> tuple[str, ...]:
        """按字符边界寻找满足实际Token预算的片段，不丢字符、不展开模型。"""
        pieces = []
        offset = 0
        while offset < len(text):
            remaining = len(text) - offset
            low = 0
            high = min(remaining, max(limit, 1))
            while self._tokens(text[offset : offset + high]) <= limit:
                low = high
                if high == remaining:
                    break
                high = min(remaining, high * 2)
            if low != remaining:
                while low + 1 < high:
                    middle = (low + high) // 2
                    if self._tokens(text[offset : offset + middle]) <= limit:
                        low = middle
                    else:
                        high = middle
            if not low:
                raise ValueError("Token预算不足以容纳一个原文字符")
            end = offset + low
            pieces.append(text[offset:end])
            offset = end
        return tuple(pieces)


class _Builder:
    """每次调用独立持有生成状态，Processor本身可重复使用。"""

    def __init__(self, processor: DocumentProcessor) -> None:
        self.policy = processor
        self.units: list[RetrievalUnit] = []
        self.issues: list[ProcessingIssue] = []

    def build(self, document: ParsedDocument) -> ProcessingResult:
        self.document = document
        self.by_id = {b.info.block_id: b for b in document.blocks}
        self.issues.extend(
            ProcessingIssue(block.info.block_id, "source_issue", message)
            for block in document.blocks
            for message in block.info.issues
        )
        pending: list[tuple[TextBlock, str]] = []

        def flush() -> None:
            if pending:
                blocks = tuple(dict((b.info.block_id, b) for b, _ in pending).values())
                self._add(blocks, "\n\n".join(t for _, t in pending), "text")
                pending.clear()

        for block in document.blocks:
            if block.info.quality_state == "excluded":
                flush()
                self._issue(block, "block_quarantined", "局部质量缺陷：保留原始证据，不生成检索单元")
                continue
            if block.info.role == "toc":
                flush()
                self._issue(block, "navigation_omitted", "目录仅保留原始证据，不生成检索单元")
                continue
            if (
                isinstance(block, FigureBlock)
                and block.asset is None
                and block.info.role != "furniture"
            ):
                self._issue(block, "figure_asset_missing", "图片资产缺失，原始块仍保留")
            if isinstance(block, TextBlock) and block.info.role not in {
                "toc",
                "furniture",
            }:
                if block.info.role == "heading":
                    flush()
                if pending and (
                    not _pages((block,))
                    or _pages((pending[-1][0],)) != _pages((block,))
                ):
                    flush()
                for piece in self.policy._split(block.text, self.policy._limit):
                    if not piece.strip():
                        continue
                    candidate = "\n\n".join([*(text for _, text in pending), piece])
                    if self.policy._tokens(candidate) > self.policy._limit:
                        flush()
                    pending.append((block, piece))
                if block.info.role == "heading":
                    flush()
            else:
                flush()
                if block.info.role == "furniture":
                    continue
                if isinstance(block, TableBlock):
                    self._table(block)
                elif isinstance(block, FigureBlock):
                    self._figure(block)
        flush()
        return ProcessingResult(document, tuple(self.units), tuple(self.issues))

    def _issue(self, block: DocumentBlock, code: str, message: str) -> None:
        self.issues.append(ProcessingIssue(block.info.block_id, code, message))

    def _add(
        self,
        blocks: tuple[DocumentBlock, ...],
        content: str,
        purpose: UnitPurpose,
        *,
        row_range: tuple[int, int] | None = None,
    ) -> None:
        if not content.strip():
            return
        if self.policy._tokens(content) > self.policy._limit:
            raise ValueError("检索单元超过Token预算")
        first = blocks[0]
        context = (
            first.context
            if isinstance(first, (TableBlock, FigureBlock))
            else RelatedContext()
        )
        context = RelatedContext(
            tuple(i for i in context.text_ids if self.by_id[i].info.role not in {"toc", "furniture"}
                  and self.by_id[i].info.quality_state == "usable"),
            tuple(i for i in context.title_ids if self.by_id[i].info.role not in {"toc", "furniture"}
                  and self.by_id[i].info.quality_state == "usable"),
        )
        related = tuple(
            self.by_id[i]
            for i in dict.fromkeys((*context.title_ids, *context.text_ids))
        )
        ids = tuple(b.info.block_id for b in blocks)
        identity = json.dumps(
            [self.document.document_id, ids, purpose, len(self.units)],
            ensure_ascii=False,
        )
        role = (
            first.info.role
            if all(b.info.role == first.info.role for b in blocks)
            else "unknown"
        )
        self.units.append(
            RetrievalUnit(
                unit_id="unit_" + hashlib.sha256(identity.encode()).hexdigest(),
                document_id=self.document.document_id,
                block_ids=ids,
                content=content,
                purpose=purpose,
                source_pages=_pages(blocks),
                context=context,
                context_source_pages=_pages(related),
                row_range=row_range,
                role=role,
                asset_ids=tuple(
                    b.asset.asset_id
                    for b in blocks
                    if isinstance(b, (TableBlock, FigureBlock)) and b.asset is not None
                ),
            )
        )

    def _context(self, block: TableBlock | FigureBlock) -> str:
        parts = []
        seen = set()
        for label, ids in (
            ("标题", block.context.title_ids),
            ("关联文本", block.context.text_ids),
        ):
            for identifier in ids:
                if identifier in seen:
                    continue
                seen.add(identifier)
                text = self.by_id[identifier]
                if text.info.role in {"toc", "furniture"} or text.info.quality_state != "usable":
                    continue
                pages = ",".join(map(str, _pages((text,)))) or "未知"
                parts.append(f"[{label} p{pages}] {text.text}")
        content = "\n".join(parts)
        if not content or not self.policy._context_limit:
            return ""
        if self.policy._tokens(content) > self.policy._context_limit:
            self._issue(
                block,
                "context_view_shortened",
                "只缩短检索视图，关联原文及引用完整保留",
            )
            content = self.policy._split(content, self.policy._context_limit)[0]
        return content

    def _text_units(
        self, block: DocumentBlock, content: str, purpose: UnitPurpose
    ) -> None:
        for piece in self.policy._split(content, self.policy._limit):
            self._add((block,), piece, purpose)

    def _figure(self, block: FigureBlock) -> None:
        text = "\n".join(
            filter(
                None, [self._context(block), *(span.text for span in block.ocr_spans)]
            )
        )
        if text.strip():
            self._text_units(block, text, "figure")
        else:
            self._issue(
                block,
                "figure_without_search_text",
                "图片保留，但尚无可用的文本检索入口",
            )

    def _table(self, block: TableBlock) -> None:
        cells = sorted(block.cells, key=lambda c: (c.row_start, c.column_start))
        # 同一父表的重复表头只在检索视图中折叠；不改写原始单元格或数据行。
        headers = []
        seen_headers = set()
        for cell in cells:
            key = (cell.column_start, cell.column_end, cell.text)
            if cell.column_header is True and key not in seen_headers:
                headers.append(cell)
                seen_headers.add(key)
        prefix = "\n".join(
            filter(
                None,
                [
                    "【表格关系未确认：以下保留原始行列文字，字段对应可能不可靠。】"
                    if block.info.quality_state == "uncertain" else "",
                    self._context(block),
                    "表头 " + _cells_text(headers) if headers else "",
                ],
            )
        )
        overview = "\n".join(
            filter(
                None, [f"表格 行数={block.row_count} 列数={block.column_count}", prefix]
            )
        )
        if self.policy._tokens(overview) > self.policy._limit:
            self._issue(
                block,
                "table_overview_shortened",
                "整表入口超限，完整表格及上下文未截断",
            )
            overview = self.policy._split(overview, self.policy._limit)[0]
        self._add((block,), overview, "table_overview")
        if not cells:
            self._issue(
                block, "table_structure_missing", "没有可用单元格，不伪造行列数据"
            )
            return
        if not headers:
            self._issue(block, "table_headers_unknown", "保留原始行列坐标，不推断表头")
        pending: list[str] = []
        start = end = 0

        def flush() -> None:
            if pending:
                self._add(
                    (block,),
                    "\n".join(filter(None, [prefix, *pending])),
                    "table_rows",
                    row_range=(start, end),
                )
                pending.clear()

        for row_start, row_end, group in _row_groups(
            [c for c in cells if c.column_header is not True]
        ):
            line = f"[行{row_start}:{row_end}] " + _cells_text(group)
            candidate = "\n".join(filter(None, [prefix, *pending, line]))
            if self.policy._tokens(candidate) > self.policy._limit:
                flush()
            if (
                self.policy._tokens("\n".join(filter(None, [prefix, line])))
                > self.policy._limit
            ):
                self._issue(
                    block,
                    "table_row_not_indexed",
                    f"行{row_start}:{row_end}超限，保留整表入口和原始单元格",
                )
                continue
            if not pending:
                start = row_start
            end = row_end
            pending.append(line)
        flush()


def _pages(blocks: tuple[DocumentBlock, ...]) -> tuple[int, ...]:
    return tuple(sorted({r.page for b in blocks for r in b.info.regions}))


def _cells_text(cells: list[TableCell]) -> str:
    return " | ".join(f"[列{c.column_start}:{c.column_end}] {c.text}" for c in cells)


def _row_groups(cells: list[TableCell]):
    """跨行单元格覆盖的行一起处理，不把主体与下属数据拆开。"""
    group: list[TableCell] = []
    start = end = 0
    for cell in cells:
        if group and cell.row_start >= end:
            yield start, end, group
            group = []
        if not group:
            start = cell.row_start
        end = max(end, cell.row_end)
        group.append(cell)
    if group:
        yield start, end, group


