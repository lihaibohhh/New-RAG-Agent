"""从已命中条目的受控引用读取原始表格；不依赖建库内部类型。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

from knowledge.contracts import KnowledgeValidationError, StoredChunk, TableEvidence
from knowledge.foundation.document_artifacts import read_document
from knowledge.rag.infrastructure.page_evidence import page_blocks
from knowledge.rag.scope import ScopeResolver, evidence_anchor


class TableEvidenceReader:
    def __init__(self, *, corpus: Any, root: str | Path, scope_resolver: ScopeResolver | None = None) -> None:
        self._corpus = corpus
        self._root = Path(root).resolve()
        self._scope_resolver = scope_resolver

    async def read(
        self, anchor_chunk_id: str, *, table_block_id: str | None = None,
        row_start: int = 0, row_end: int | None = None, max_chars: int = 4000,
        page_scope: bool = False, row_query: str = "",
    ) -> tuple[TableEvidence, ...]:
        if not isinstance(anchor_chunk_id, str) or not anchor_chunk_id.strip():
            raise KnowledgeValidationError("anchor_chunk_id不能为空")
        if anchor_chunk_id.startswith(("table_evidence_","figure_evidence_", "page_evidence_")):
            raise KnowledgeValidationError("临时证据ID不能查库，请使用结果中的原始anchor_chunk_id")
        if (
            isinstance(row_start, bool) or not isinstance(row_start, int) or row_start < 0
            or (row_end is not None and (
                isinstance(row_end, bool) or not isinstance(row_end, int) or row_end <= row_start
            ))
            or isinstance(max_chars, bool) or not isinstance(max_chars, int)
            or not 512 <= max_chars <= 16000
            or not isinstance(page_scope,bool) or not isinstance(row_query,str) or len(row_query)>200
        ):
            raise KnowledgeValidationError("表格行范围或读取预算无效")
        anchor = await evidence_anchor(self._corpus, anchor_chunk_id, self._scope_resolver)
        if anchor is None:
            return ()
        return await asyncio.to_thread(
            self._read, anchor, table_block_id, row_start, row_end, max_chars, page_scope, row_query
        )

    def _read(self, anchor: StoredChunk, target, start, end, budget, page_scope=False, row_query=""):
        metadata = anchor.metadata
        document_id = metadata.get("document_id")
        field = "block_ids_json" if metadata.doc_type == "table" else "adjacent_table_block_ids_json"
        if metadata.doc_type not in ({"text", "table", "image"} if page_scope else {"text", "table"}) or not document_id:
            return ()
        document = None
        if page_scope:
            if target is None:
                raise KnowledgeValidationError("页内读表必须先从图表目录选择table_block_id")
            document=read_document(self._root,document_id)
            references=[b["info"]["block_id"] for b in page_blocks(anchor,document,"table")]
        else:
            references = json.loads(metadata.get(field, "[]"))
        if not isinstance(references, list) or not all(isinstance(i, str) for i in references):
            raise ValueError("无效表格引用")
        if target is not None and target not in references:
            raise KnowledgeValidationError("目标表格不属于该命中条目的可读证据")
        references = [target] if target is not None else list(dict.fromkeys(references))[:2]
        if not references:
            return ()
        document = document or read_document(self._root, document_id)
        if document.get("source_file") != metadata.source_file:
            raise ValueError("证据来源与命中来源不一致")
        blocks = {b["info"]["block_id"]: b for b in document["blocks"]}
        results = []
        for reference in references:
            block = blocks.get(reference)
            if (
                not block or block.get("kind") != "table"
                or block["info"]["document_id"] != document_id
                or block["info"].get("role") in {"toc", "furniture"}
                or block["info"].get("quality_state") == "excluded"
            ):
                continue
            if block["info"].get("quality_state", "usable") not in {"usable", "uncertain"}:
                raise ValueError("保存的块质量状态无效")
            rendered=_render(document, block, anchor.chunk_id, start, end, budget, row_query)
            if rendered is not None:
                results.append(rendered)
        return tuple(results)


def _cells(cells):
    return " | ".join(
        f"[列{c['column_start']}:{c['column_end']}] "
        + c["text"].replace("\n", "\\n").replace("\r", "\\r") for c in cells
    )


def _groups(cells):
    group, start, end = [], 0, 0
    for cell in sorted(cells, key=lambda c: (c["row_start"], c["column_start"])):
        if group and cell["row_start"] >= end:
            yield start, end, group
            group = []
        if not group:
            start = cell["row_start"]
        end = max(end, cell["row_end"])
        group.append(cell)
    if group:
        yield start, end, group


def _render(document, block, anchor_id, start, end, budget, row_query=""):
    total = block.get("row_count") or 0
    columns = block.get("column_count") or 0
    cells = block.get("cells", [])
    for cell in cells:
        values = [cell.get(k) for k in ("row_start", "row_end", "column_start", "column_end")]
        if (
            any(isinstance(v, bool) or not isinstance(v, int) for v in values)
            or not 0 <= values[0] < values[1] <= total
            or not 0 <= values[2] < values[3] <= columns
            or not isinstance(cell.get("text"), str)
        ):
            raise ValueError("保存的表格单元格结构无效")
    if start >= total and total:
        raise KnowledgeValidationError("起始行超过表格范围")
    limit = min(end if end is not None else total, total)
    headers, seen = [], set()
    for cell in cells:
        key = (cell["column_start"], cell["column_end"], cell["text"])
        if cell.get("column_header") is True and key not in seen:
            headers.append(cell)
            seen.add(key)
    issues = list(block["info"].get("issues", []))
    issues.extend(block["info"].get("quality_reasons", []))
    # 与建库的结构质量规则一致；仅题注关联不确定不否定单元格关系。
    reasons = set(block["info"].get("quality_reasons", []))
    uncertain = block["info"].get("quality_state") == "uncertain" and (
        "table_context_layout" not in reasons
        or bool(reasons - {"table_context_layout", "table_native_text_difference", "table_preview_unavailable"})
    )
    if uncertain:
        issues.append("table_relations_unconfirmed")
    if not headers:
        issues.append("table_headers_unknown")
    if not cells:
        issues.append("table_structure_missing")
    parts = [f"表格：{total}行，{columns}列。行号从0起始，区间右开。"]
    if uncertain:
        parts.append("【表格关系未确认：以下仅为原始行列文字，字段对应可能不可靠。】")
    if headers:
        parts.append("表头 " + _cells(headers))
    rows = [g for g in _groups([c for c in cells if c.get("column_header") is not True])
            if g[1] > start and g[0] < limit]
    if row_query.strip():
        def norm(text):
            return "".join(unicodedata.normalize("NFKC",text).casefold().split())
        terms=[norm(t) for t in row_query.split()]
        rows=[g for g in rows if all(t in norm(" ".join(c["text"] for c in g[2])) for t in terms)]
        if not rows:
            return None
        issues.append("table_rows_selected_by_query")
    consumed, next_row = [], None
    if len("\n".join(parts)) > budget:
        parts = [parts[0]]
        issues.append("table_headers_exceed_budget")
        next_row = rows[0][0] if rows else None
    else:
        for first, last, group in rows:
            line = f"[行{first}:{last}] " + _cells(group)
            if len("\n".join([*parts, line])) > budget:
                next_row = first
                if not consumed:
                    issues.append("table_row_exceeds_budget")
                break
            parts.append(line)
            consumed.append((first, last))
    actual_start = consumed[0][0] if consumed else start
    actual_end = consumed[-1][1] if consumed else start
    omitted = bool(row_query.strip()) or next_row is not None or actual_start > 0 and any(
        c["row_start"] < actual_start and c.get("column_header") is not True for c in cells
    ) or actual_end < total and any(
        c["row_end"] > actual_end and c.get("column_header") is not True for c in cells
    )
    if next_row is None and actual_end < total and consumed and not row_query.strip():
        next_row = actual_end
    pages = tuple(sorted({r["page"] for r in block["info"]["regions"]}))
    identity_parts=[document["document_id"], block["info"]["block_id"], actual_start, actual_end]
    if row_query.strip():
        identity_parts.append(row_query)
    identity = json.dumps(identity_parts)
    return TableEvidence(
        evidence_id="table_evidence_" + hashlib.sha256(identity.encode()).hexdigest(),
        anchor_chunk_id=anchor_id, document_id=document["document_id"],
        table_block_id=block["info"]["block_id"], source_file=document["source_file"],
        source_pages=pages, content="\n".join(parts), row_start=actual_start,
        row_end=actual_end, total_rows=total, truncated=bool(omitted or not cells),
        next_row_start=next_row, issues=tuple(dict.fromkeys(issues)),
    )
