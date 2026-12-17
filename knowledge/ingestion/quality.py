"""PDF原始结构及检索入口的统一准入检查，不判断模型回答准确率。"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import json
from statistics import median
from typing import Literal
import unicodedata

from knowledge.foundation.pdf_images import PdfCropRef

from knowledge.ingestion.document_processing import (
    AssetRef,
    FigureBlock,
    JsonDocumentStore,
    ParsedDocument,
    ProcessingResult,
    TableBlock,
    TextBlock,
)
from knowledge.ingestion.document_processing.navigation import navigation_only
from knowledge.ingestion.document_processing.noise import noise_only, suppression_reason


def _check_image(store: JsonDocumentStore, asset: AssetRef | PdfCropRef) -> None:
    # 可重建引用由文档契约校验坐标/来源，源PDF由文档级质检核验；不提前生成像素。
    if isinstance(asset, PdfCropRef):
        asset.validate()
    else:
        store.load_asset(asset)


@dataclass(frozen=True)
class QualityFinding:
    code: str
    severity: Literal["error", "warning"]
    block_id: str | None = None
    page: int | None = None
    details: dict = field(default_factory=dict)
    scope: Literal["document", "block"] = "document"


@dataclass(frozen=True)
class QualityReport:
    document_id: str
    parser_name: str
    findings: tuple[QualityFinding, ...] = ()

    @property
    def accepted(self) -> bool:
        """仅文档级错误阻断整篇；块级错误仍须由apply_quality_decisions隔离。"""
        return not any(
            item.severity == "error" and item.scope == "document"
            for item in self.findings
        )

    @property
    def excluded_block_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                f.block_id
                for f in self.findings
                if f.scope == "block" and f.severity == "error" and f.block_id
            )
        )

    @property
    def uncertain_block_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                f.block_id
                for f in self.findings
                if f.block_id
                and f.code
                in {
                    "table_headers_unconfirmed",
                    "table_columns_unmapped",
                    "table_native_coverage_unverified",
                    "table_alignment_repaired",
                    "table_context_layout",
                    "figure_vision_generated",
                    "figure_context_layout",
                    "table_spans_geometry_unverified",
                }
                and f.block_id not in self.excluded_block_ids
            )
        )

    @property
    def needs_takeover(self) -> bool:
        """Local重试条件独立于最终文档准入，不接纳早停的部分文档。"""
        return not self.accepted or bool(
            self.excluded_block_ids or self.uncertain_block_ids
        )

    @property
    def status(self) -> str:
        if not self.accepted:
            return "rejected"
        if self.excluded_block_ids:
            return "accepted_partial"
        if self.uncertain_block_ids or any(
            f.severity == "warning" for f in self.findings
        ):
            return "accepted_with_warnings"
        return "accepted"

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "accepted": self.accepted,
            "status": self.status,
            "excluded_block_ids": self.excluded_block_ids,
            "uncertain_block_ids": self.uncertain_block_ids,
            "needs_takeover": self.needs_takeover,
        }


def apply_quality_decisions(
    document: ParsedDocument, report: QualityReport
) -> ParsedDocument:
    """只附加决策，不删除原始块、单元格、资产或上下文引用。"""
    if report.document_id != document.document_id:
        raise ValueError("质量报告与文档身份不一致")
    excluded, uncertain = (
        set(report.excluded_block_ids),
        set(report.uncertain_block_ids),
    )
    blocks = []
    for block in document.blocks:
        identifier = block.info.block_id
        state = (
            "excluded"
            if identifier in excluded
            else ("uncertain" if identifier in uncertain else "usable")
        )
        reasons = (
            tuple(
                dict.fromkeys(
                    f.code for f in report.findings if f.block_id == identifier
                )
            )
            if state != "usable"
            else ()
        )
        blocks.append(
            replace(
                block,
                info=replace(block.info, quality_state=state, quality_reasons=reasons),
            )
        )
    return replace(document, blocks=tuple(blocks))


class PdfQualityError(RuntimeError):
    """证据保留但未通过入库门槛，不得回填为成功解析。"""


def _characters(text: str) -> Counter:
    return Counter(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def _table_words(pdf, block: TableBlock) -> str | None:
    """使用原页文字核对表内覆盖；坐标未知或扫描页不能据此证明完整。"""
    import fitz

    if not block.info.regions or any(r.bbox is None for r in block.info.regions):
        return None
    words = []
    for region in block.info.regions:
        page = pdf[region.page - 1]
        x0, y0, x1, y1 = region.bbox
        for word in page.get_text("words"):
            box = fitz.Rect(word[:4]) * page.rotation_matrix
            x = (box.x0 + box.x1) / (2 * page.rect.width)
            y = (box.y0 + box.y1) / (2 * page.rect.height)
            if x0 <= x <= x1 and y0 <= y <= y1:
                words.append(word[4])
    return " ".join(words)


def table_structure_findings(block: TableBlock) -> tuple[QualityFinding, ...]:
    """表格结构与关系标记检查；Local预检可据此早停并请求重试。"""
    page = block.info.regions[0].page if block.info.regions else None

    def finding(code, severity="error", **details):
        return QualityFinding(
            code, severity, block.info.block_id, page, details, scope="block"
        )

    if not block.cells or not block.row_count or not block.column_count:
        return (finding("table_structure_missing"),)
    headers = [c for c in block.cells if c.column_header is True and c.text.strip()]
    data = [c for c in block.cells if c.column_header is not True and c.text.strip()]
    if data and not headers:
        return (finding("table_headers_unconfirmed", "warning"),)
    mapped = {i for c in headers for i in range(c.column_start, c.column_end)}
    uncovered = sorted(
        {i for c in data for i in range(c.column_start, c.column_end)} - mapped
    )
    findings = (
        [finding("table_columns_unmapped", "warning", columns=uncovered)]
        if uncovered
        else []
    )
    anchors = {}
    for cell in data:
        if (
            cell.row_end - cell.row_start == 1
            and cell.column_end - cell.column_start == 1
            and len(cell.regions) == 1
            and cell.regions[0].bbox is not None
        ):
            box = cell.regions[0].bbox
            anchors.setdefault(cell.row_start, []).append((box[1] + box[3]) / 2)
    centers = {
        row: median(values) for row, values in anchors.items() if len(values) >= 2
    }
    ordered = sorted(centers)
    gaps = [centers[b] - centers[a] for a, b in zip(ordered, ordered[1:]) if b == a + 1]
    if len(gaps) >= 3 and min(gaps) > 0:
        step = median(gaps)
        groups = {}
        if max(gaps) <= 1.5 * step:
            for cell in data:
                rows = list(range(cell.row_start, cell.row_end))
                if (
                    len(rows) < 3
                    or cell.column_end - cell.column_start != 1
                    or not all(r in centers for r in rows)
                    or len(cell.regions) != 1
                    or cell.regions[0].bbox is None
                ):
                    continue
                box = cell.regions[0].bbox
                offset = (
                    (box[1] + box[3]) / 2 - sum(centers[r] for r in rows) / len(rows)
                ) / step
                if 0.4 < abs(offset) < 1.6:
                    groups.setdefault(cell.column_start, []).append(
                        (cell.row_start, cell.row_end, offset)
                    )
            for spans in groups.values():
                spans.sort()
                if any(
                    a[1] == b[0] and abs(a[2] - b[2]) <= 0.25
                    for a, b in zip(spans, spans[1:])
                ):
                    findings.append(
                        finding(
                            "table_spans_geometry_unverified", "warning", spans=spans
                        )
                    )
                    break
    return tuple(findings)


def assess_document_quality(
    document: ParsedDocument, store: JsonDocumentStore
) -> QualityReport:
    """两种解析器共用结构、来源和原页表格覆盖检查。"""
    findings: list[QualityFinding] = []
    document.validate()
    if not document.blocks:
        findings.append(QualityFinding("document_empty", "error"))
    for warning in document.warnings:
        if warning.startswith("local_precheck_aborted:"):
            findings.append(
                QualityFinding(
                    "local_precheck_aborted", "error", details={"warning": warning}
                )
            )
        if warning.startswith(
            ("docling_conversion_status:", "docling_reported_errors:", "page_")
        ) and any(
            marker in warning
            for marker in (
                "docling_conversion_status:",
                "docling_reported_errors:",
                "failed:",
            )
        ):
            findings.append(
                QualityFinding(
                    "parser_reported_incomplete", "error", details={"warning": warning}
                )
            )
    pdf = None
    try:
        if document.source_pdf is not None:
            import fitz

            try:
                pdf = fitz.open(store.resolve_source_pdf(document.source_pdf))
                if document.page_count is not None and len(pdf) != document.page_count:
                    findings.append(
                        QualityFinding("source_page_count_mismatch", "error")
                    )
            except (OSError, ValueError) as exc:
                findings.append(
                    QualityFinding(
                        "source_pdf_unavailable",
                        "error",
                        details={"error_type": type(exc).__name__},
                    )
                )
        else:
            findings.append(QualityFinding("source_pdf_unavailable", "error"))
        if document.raw_parse_asset is not None:
            store.load_asset(document.raw_parse_asset)
        else:
            findings.append(QualityFinding("raw_parse_asset_unavailable", "error"))
        for block in document.blocks:
            page = block.info.regions[0].page if block.info.regions else None

            def add(code, severity="error", **details):
                findings.append(
                    QualityFinding(
                        code,
                        severity,
                        block.info.block_id,
                        page,
                        details,
                        scope="block",
                    )
                )

            if block.info.role == "furniture":
                continue
            if not block.info.regions:
                add("block_source_unknown")
            if isinstance(block, FigureBlock) and (block.context.layout_ids or any(
                link.method == "layout" for link in block.context_links
            )):
                add("figure_context_layout", "warning")
            if isinstance(block, FigureBlock) and block.context_view is not None:
                try:
                    _check_image(store, block.context_view.asset)
                except (OSError, ValueError):
                    add("figure_context_view_unavailable", "warning")
            if isinstance(block, TableBlock) and block.context.layout_ids:
                add("table_context_layout", "warning")
            if isinstance(block, FigureBlock) and block.vision is not None:
                add("figure_vision_generated", "warning")
                try:
                    _check_image(store, block.asset)
                    if (
                        block.context_view is not None
                        and block.vision.input_asset_id
                        == block.context_view.asset.asset_id
                    ):
                        _check_image(store, block.context_view.asset)
                    store.load_asset(block.vision.response_asset)
                except (OSError, ValueError) as exc:
                    add(
                        "figure_vision_evidence_unavailable",
                        error_type=type(exc).__name__,
                    )
            if not isinstance(block, TableBlock) or block.info.role == "toc":
                continue
            if "table_alignment_repaired" in block.info.issues:
                add("table_alignment_repaired", "warning")
            findings.extend(table_structure_findings(block))
            if not block.cells:
                continue
            source_text = _table_words(pdf, block) if pdf is not None else None
            native = _characters(source_text or "")
            if not native:
                add("table_native_coverage_unverified", "warning")
            else:
                represented = _characters(" ".join(c.text for c in block.cells))
                missing = sum((native - represented).values())
                total = sum(native.values())
                # 少量字体/字符分词差异仅告警；显著缺失触发整篇接管或隔离。
                if missing >= 8 and missing / total > 0.02:
                    add(
                        "table_native_text_missing",
                        missing_chars=missing,
                        native_chars=total,
                        missing_ratio=round(missing / total, 4),
                    )
                elif missing:
                    add(
                        "table_native_text_difference",
                        "warning",
                        missing_chars=missing,
                        native_chars=total,
                    )
            if block.asset is not None:
                try:
                    _check_image(store, block.asset)
                except (OSError, ValueError):
                    add("table_preview_unavailable", "warning")
    finally:
        if pdf is not None:
            pdf.close()
    return QualityReport(document.document_id, document.parser_name, tuple(findings))


def assess_processing_quality(result: ProcessingResult) -> QualityReport:
    """最终检查可检索性与诊断；完整父表可读取时允许行入口缺失但显式告警。"""
    findings = []
    if not result.units and not (navigation_only(result.document) or noise_only(result.document)):
        findings.append(QualityFinding("no_retrieval_units", "error"))
    indexed = {identifier for u in result.units for identifier in u.block_ids}
    by_id = {b.info.block_id: b for b in result.document.blocks}
    for unit in result.units:
        if unit.document_id != result.document.document_id or any(
            i not in by_id for i in unit.block_ids
        ):
            findings.append(QualityFinding("unit_source_mismatch", "error"))
            continue
        if any(by_id[i].info.quality_state == "excluded" for i in unit.block_ids):
            findings.append(QualityFinding("excluded_block_indexed", "error"))
        if any(suppression_reason(by_id[i]) for i in unit.block_ids):
            findings.append(QualityFinding("retrieval_noise_indexed", "error"))
        if (
            any(
                isinstance(by_id[i], TableBlock)
                and by_id[i].structure_uncertain
                for i in unit.block_ids
            )
            and "关系未确认" not in unit.content
        ):
            findings.append(QualityFinding("uncertain_table_notice_missing", "error"))
    for block in result.document.blocks:
        if (
            block.info.role in {"toc", "furniture"}
            or block.info.quality_state == "excluded"
            or suppression_reason(block)
        ):
            continue
        if (
            isinstance(block, (TableBlock, TextBlock))
            and block.info.block_id not in indexed
        ):
            if isinstance(block, TableBlock) or block.text.strip():
                findings.append(
                    QualityFinding("block_not_indexed", "error", block.info.block_id)
                )
    for issue in result.issues:
        findings.append(
            QualityFinding(
                issue.code,
                "warning",
                issue.block_id,
                details={"message": issue.message},
            )
        )
    return QualityReport(
        result.document.document_id, result.document.parser_name, tuple(findings)
    )


def snapshot_attempt(
    document: ParsedDocument, store: JsonDocumentStore, report: QualityReport
) -> dict:
    asset = store.save_asset(
        json.dumps(document.to_dict(), ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        ),
        media_type="application/json",
    )
    return {
        "parser": document.parser_name,
        "document_snapshot": asdict(asset),
        "quality": report.to_dict(),
    }
