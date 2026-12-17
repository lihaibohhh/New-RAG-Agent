"""两种PDF结构化适配器共用的来源身份、坐标和裁剪支持。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from knowledge.foundation.pdf_images import PdfCropRef

from knowledge.ingestion.document_processing import (
    AssetRef,
    JsonDocumentStore,
    SourceRegion,
)
from knowledge.ingestion.document_processing.navigation import NavigationLine


def navigation_lines_from_page(page, native: dict | None = None) -> tuple[NavigationLine, ...]:
    """适配PDF页面文字和坐标；判别规则本身不依赖PDF库。"""
    if native is None:
        import fitz

        native = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    lines = []
    for block in native.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            region = fitz_region(page, page.number + 1, line.get("bbox", block.get("bbox")))
            lines.append(NavigationLine(text, region.bbox))
    return tuple(lines)


def document_id(path: str) -> str:
    return "doc_" + hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()


def block_id(document: str, native_ref: str, segment: str = "full") -> str:
    return f"{document}::{segment}::{native_ref}"


def region_from_bbox(
    page: int,
    bbox: tuple | list | None,
    width: float,
    height: float,
    *,
    bottom_left: bool = False,
) -> SourceRegion:
    """转换可见页面坐标；未知或完全越界时保留页码、不伪造全页框。"""
    if bbox is None or len(bbox) != 4 or width <= 0 or height <= 0:
        return SourceRegion(page)
    values = tuple(float(v) for v in bbox)
    if not all(math.isfinite(v) for v in values):
        return SourceRegion(page)
    x0, y0, x1, y1 = values
    if bottom_left:
        y0, y1 = height - y1, height - y0
    x0, x1 = max(0.0, min(x0, x1)), min(width, max(x0, x1))
    y0, y1 = max(0.0, min(y0, y1)), min(height, max(y0, y1))
    if x0 >= x1 or y0 >= y1:
        return SourceRegion(page)
    return SourceRegion(page, (x0 / width, y0 / height, x1 / width, y1 / height))


def fitz_region(page, page_no: int, bbox: tuple | list) -> SourceRegion:
    """PyMuPDF文字/图片坐标未旋转，先转换到可见页面坐标。"""
    import fitz

    rectangle = fitz.Rect(bbox) * page.rotation_matrix
    return region_from_bbox(
        page_no, tuple(rectangle), page.rect.width, page.rect.height
    )


def docling_region(
    page, page_no: int, bbox, width: float, height: float, *, bottom_left: bool = False
) -> SourceRegion:
    """根据原生页面比例识别90/270度未旋转坐标；不匹配时保留未知框。"""
    import fitz

    region = region_from_bbox(page_no, bbox, width, height, bottom_left=bottom_left)
    if region.bbox is None:
        return region
    ratio = width / height
    if abs(ratio - page.rect.width / page.rect.height) <= 0.01:
        return region
    unrotated = page.rect * page.derotation_matrix
    if (
        page.rotation in (90, 270)
        and abs(ratio - unrotated.width / unrotated.height) <= 0.01
    ):
        x0, y0, x1, y1 = region.bbox
        box = (
            fitz.Rect(
                x0 * unrotated.width,
                y0 * unrotated.height,
                x1 * unrotated.width,
                y1 * unrotated.height,
            )
            * page.rotation_matrix
        )
        return region_from_bbox(page_no, tuple(box), page.rect.width, page.rect.height)
    return SourceRegion(page_no)


def crop_preview(
    page, region: SourceRegion, store: JsonDocumentStore
) -> AssetRef | PdfCropRef | None:
    """从原PDF渲染已定位区域，兼容矢量图；不执行图表检测或理解。"""
    import fitz

    if region.bbox is None:
        return None
    if store.defer_images:
        return store.reference_crop(page.parent.name, region.page, region.bbox)
    x0, y0, x1, y1 = region.bbox
    clip = fitz.Rect(
        x0 * page.rect.width,
        y0 * page.rect.height,
        x1 * page.rect.width,
        y1 * page.rect.height,
    )
    pixmap = page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), clip=clip, alpha=False)
    if pixmap.width == 0 or pixmap.height == 0:
        return None
    return store.save_asset(
        pixmap.tobytes("png"),
        media_type="image/png",
        width_px=pixmap.width,
        height_px=pixmap.height,
    )
