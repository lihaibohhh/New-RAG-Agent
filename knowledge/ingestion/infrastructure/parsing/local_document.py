"""本地原始文档提取：保留pdfplumber单元格与PyMuPDF页面区域。"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    BlockInfo,
    DocumentValidationError,
    FigureBlock,
    JsonDocumentStore,
    ParsedDocument,
    SourceRegion,
    TableBlock,
    TableCell,
    TextBlock,
)
from knowledge.ingestion.parsing import source_identity
from knowledge.ingestion.quality import table_structure_findings
from knowledge.ingestion.document_processing.navigation import classify_navigation

from .document_support import (
    block_id,
    crop_preview,
    document_id,
    fitz_region,
    navigation_lines_from_page,
    region_from_bbox,
)


_COL_GAP_RATIO = 0.12


def _overlap_ratio(b1: tuple, b2: tuple) -> float:
    """计算两个 bbox 的交集面积 / b1 面积（用于判断 b1 是否在 b2 内部）。"""
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_b1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    return inter / area_b1


def _detect_and_sort_columns(blocks: list, page_width: float) -> list:
    """正文和表格统一排序；跨栏元素分隔阅读带，带内先左栏后右栏。"""
    if not blocks:
        return blocks

    mid = page_width / 2
    left_blocks = [b for b in blocks if b["bbox"][2] <= mid]
    right_blocks = [b for b in blocks if b["bbox"][0] >= mid]

    # 双栏判断：两侧均有内容，且中间有明显空白带
    is_two_col = False
    if left_blocks and right_blocks:
        left_x1_max = max(b["bbox"][2] for b in left_blocks)
        right_x0_min = min(b["bbox"][0] for b in right_blocks)
        gap = right_x0_min - left_x1_max
        if gap > page_width * _COL_GAP_RATIO:
            is_two_col = True

    if is_two_col:
        spanning = sorted(
            [b for b in blocks if b["bbox"][0] < mid < b["bbox"][2]],
            key=lambda b: b["bbox"][1],
        )
        pending = left_blocks + right_blocks
        result = []
        for span in spanning:
            above = [b for b in pending if b["bbox"][3] <= span["bbox"][1]]
            overlapping = [
                b for b in pending
                if b not in above and b["bbox"][1] < span["bbox"][3]
            ]
            result.extend(sorted(above, key=lambda b: (b["bbox"][0] >= mid, b["bbox"][1])))
            # 跨栏元素与窄栏元素重叠时只给出稳定展示顺序，不生成邻居。
            if overlapping:
                result.extend({**b, "reading_order_reliable": False} for b in overlapping)
                span = {**span, "reading_order_reliable": False}
            result.append(span)
            pending = [b for b in pending if b not in above and b not in overlapping]
        result.extend(sorted(pending, key=lambda b: (b["bbox"][0] >= mid, b["bbox"][1])))
        return result
    else:
        # 单栏：整体按 y 排序即可
        return sorted(blocks, key=lambda b: b["bbox"][1])


def load_structured_document(
    request: ParseRequest, store: JsonDocumentStore, *,
    precheck_tables: bool = False,
) -> ParsedDocument:
    """提取已有可识别区域，不推断表头、图题或图中数据系列。"""
    import fitz
    import pdfplumber

    if request.ocr_policy == "force":
        raise ValueError("本地结构化解析不支持强制OCR，请使用Docling")
    source_file, industry = source_identity(request.file_path, request.source_root)
    identifier = document_id(request.file_path)
    blocks = []
    snapshot = {"parser": "local", "pages": []}
    warnings = []
    aborted = False
    with (
        fitz.open(request.file_path) as pdf,
        pdfplumber.open(request.file_path) as plumber,
    ):
        for page_index, page in enumerate(pdf):
            page_no = page_index + 1
            native = page.get_text(
                "dict", flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_IMAGES
            )
            record = {
                "page": page_no,
                "width": page.rect.width,
                "height": page.rect.height,
                "rotation": page.rotation,
                "texts": [],
                "tables": [],
                "pictures": [],
            }
            snapshot["pages"].append(record)
            page_lines = navigation_lines_from_page(page, native)
            navigation = classify_navigation(page_lines)
            if navigation.confirmed:
                record["navigation"] = asdict(navigation)
                record["texts"] = [b for b in native.get("blocks", []) if b.get("type") == 0]
                issues = (*navigation.reasons, *(("navigation_mixed_page_omitted",) if navigation.mixed_content else ()))
                blocks.append(TextBlock(BlockInfo(
                    block_id(identifier, f"pages/{page_no}/navigation"), identifier,
                    (SourceRegion(page_no, (0., 0., 1., 1.)),), role="toc",
                    native_ref=f"pages/{page_no}/navigation", reading_order=len(blocks), issues=issues,
                ), "\n".join(line.text for line in page_lines)))
                continue
            elements = []
            table_regions = []
            native_page = plumber.pages[page_index]
            aligned = (
                abs(native_page.width - page.rect.width) <= 2
                and abs(native_page.height - page.rect.height) <= 2
            )
            try:
                found_tables = native_page.find_tables()
            except Exception as exc:
                found_tables = []
                warnings.append(
                    f"page_{page_no}: table_detection_failed:{type(exc).__name__}"
                )
            for index, table in enumerate(found_tables):
                reference = f"pages/{page_no}/tables/{index}"
                try:
                    matrix = table.extract() or []
                    rows = [list(row.cells) for row in table.rows]
                except Exception as exc:
                    matrix, rows = [], []
                    warnings.append(
                        f"page_{page_no}: table_extraction_failed:{type(exc).__name__}"
                    )
                record["tables"].append(
                    {"bbox": tuple(table.bbox), "matrix": matrix, "cell_boxes": rows}
                )
                region = (
                    region_from_bbox(
                        page_no, table.bbox, page.rect.width, page.rect.height
                    )
                    if aligned
                    else SourceRegion(page_no)
                )
                issues = [] if aligned else ["coordinate_system_mismatch"]
                if not matrix:
                    issues.append("table_structure_missing")
                info = BlockInfo(
                    block_id(identifier, reference),
                    identifier,
                    (region,),
                    native_ref=reference,
                )
                try:
                    cells, row_count, column_count = _table_cells(
                        matrix,
                        rows,
                        page_no,
                        native_page.width,
                        native_page.height,
                        aligned,
                    )
                    block = TableBlock(info, row_count, column_count, cells)
                    ParsedDocument(
                        identifier, source_file, "local", (block,), page_count=len(pdf)
                    ).validate()
                except (DocumentValidationError, ValueError, IndexError, TypeError):
                    block = TableBlock(info)
                    issues.append("invalid_table_structure_preserved_in_native_json")
                if precheck_tables:
                    failed = table_structure_findings(block)
                    if failed:
                        warnings.append(f"local_precheck_aborted:page_{page_no}:{failed[0].code}")
                        record["texts"] = [b for b in native.get("blocks", []) if b.get("type") == 0]
                        blocks.extend(e["block"] for e in _detect_and_sort_columns(elements, 1.0))
                        blocks.append(replace(block, info=replace(info, issues=tuple(issues))))
                        aborted = True
                        break
                asset = _preview(page, region, store, issues)
                block = replace(
                    block, info=replace(info, issues=tuple(issues)), asset=asset
                )
                elements.append(_element(block, region))
                if region.bbox is not None and block.cells:
                    table_regions.append(region.bbox)

            if aborted:
                break

            for block_index, native_block in enumerate(native.get("blocks", [])):
                if native_block.get("type") == 1:
                    reference = f"pages/{page_no}/pictures/{block_index}"
                    region = fitz_region(page, page_no, native_block["bbox"])
                    issues = []
                    asset = _preview(page, region, store, issues)
                    info = BlockInfo(
                        block_id(identifier, reference),
                        identifier,
                        (region,),
                        native_ref=reference,
                        issues=tuple(issues),
                    )
                    block = FigureBlock(info, asset)
                    record["pictures"].append(
                        {
                            "bbox": native_block["bbox"],
                            "asset_id": asset.asset_id if asset else None,
                        }
                    )
                    elements.append(_element(block, region))
                elif native_block.get("type") == 0:
                    record["texts"].append(native_block)
                    for line_index, line in enumerate(native_block.get("lines", [])):
                        text = "".join(
                            span.get("text", "") for span in line.get("spans", [])
                        )
                        if not text.strip():
                            continue
                        region = fitz_region(
                            page, page_no, line.get("bbox", native_block["bbox"])
                        )
                        if region.bbox is not None and any(
                            _overlap_ratio(region.bbox, table_box) >= 0.4
                            for table_box in table_regions
                        ):
                            continue
                        reference = f"pages/{page_no}/texts/{block_index}/{line_index}"
                        info = BlockInfo(
                            block_id(identifier, reference),
                            identifier,
                            (region,),
                            native_ref=reference,
                            role="unknown",
                        )
                        elements.append(_element(TextBlock(info, text), region))
            for element in _detect_and_sort_columns(elements, 1.0):
                block = element["block"]
                reliable = (
                    aligned
                    and all(r.bbox is not None for r in block.info.regions)
                    and element.get("reading_order_reliable", True)
                )
                issues = block.info.issues + (
                    () if reliable else ("reading_order_unavailable",)
                )
                blocks.append(
                    replace(
                        block,
                        info=replace(
                            block.info,
                            reading_order=len(blocks) if reliable else None,
                            issues=issues,
                        ),
                    )
                )
        source_asset = store.save_asset(
            Path(request.file_path).read_bytes(), media_type="application/pdf"
        )
        raw_asset = store.save_asset(
            json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            media_type="application/json",
        )
        document = ParsedDocument(
            identifier,
            source_file,
            "local",
            tuple(blocks),
            page_count=len(pdf),
            parser_version=f"pymupdf={fitz.VersionBind};pdfplumber={pdfplumber.__version__}",
            source_asset=source_asset,
            raw_parse_asset=raw_asset,
            industry=industry,
            warnings=tuple(warnings),
        )
    document.validate()
    store.save(document)
    return document


def _preview(page, region, store, issues):
    try:
        asset = crop_preview(page, region, store)
    except Exception:
        asset = None
    if asset is None:
        issues.append("preview_unavailable")
    return asset


def _element(block, region):
    if region.bbox is None:
        box = (0.0, 0.0, 0.0, 0.0)
    else:
        x0, y0, x1, y1 = region.bbox
        # 排序在归一化坐标进行，调用方传入归一化宽度即可。
        box = (x0, y0, x1, y1)
    return {"block": block, "text": "", "bbox": box}


def _table_cells(matrix, rows, page_no, width, height, aligned):
    row_count = max(len(matrix), len(rows)) or None
    column_count = max((len(row) for row in [*matrix, *rows]), default=0) or None
    x_starts = sorted({box[0] for row in rows for box in row if box is not None})
    y_starts = sorted({box[1] for row in rows for box in row if box is not None})
    cells = []
    seen = {}
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            box = (
                rows[row_index][column_index]
                if row_index < len(rows) and column_index < len(rows[row_index])
                else None
            )
            if box is None and value is None:
                continue
            if box is not None:
                key = tuple(box)
                if key in seen:
                    if value is not None and value != seen[key]:
                        raise DocumentValidationError("同一物理单元格出现冲突原文")
                    continue
                seen[key] = value
            row_end = row_index + 1
            column_end = column_index + 1
            if box is not None:
                row_end = max(row_end, sum(y < box[3] - 0.01 for y in y_starts))
                column_end = max(column_end, sum(x < box[2] - 0.01 for x in x_starts))
            regions = (
                (region_from_bbox(page_no, box, width, height),)
                if box is not None and aligned
                else ()
            )
            cells.append(
                TableCell(
                    row_index,
                    row_end,
                    column_index,
                    column_end,
                    value if value is not None else "",
                    regions=regions,
                )
            )
    return tuple(cells), row_count, column_count
