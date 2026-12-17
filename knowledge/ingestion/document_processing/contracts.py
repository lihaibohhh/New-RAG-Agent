"""建库文档处理契约；结构化原文与派生检索单元分别管理。"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
import math
from typing import Literal

from knowledge.foundation.pdf_images import PdfCropRef


BlockRole = Literal["body", "heading", "caption", "note", "toc", "furniture", "unknown"]
_ROLES = {"body", "heading", "caption", "note", "toc", "furniture", "unknown"}


class DocumentValidationError(ValueError):
    """原始证据的结构或引用不一致。"""


@dataclass(frozen=True)
class SourceRegion:
    """原PDF物理页码从1开始；bbox为可见页面左上角原点的归一化坐标。"""

    page: int
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class AssetRef:
    """外部文件引用；不内嵌PDF、图片或原生响应字节。"""

    asset_id: str
    storage_key: str
    media_type: str
    sha256: str | None = None
    width_px: int | None = None
    height_px: int | None = None

    def validate(self) -> None:
        _validate_asset(self)


@dataclass(frozen=True)
class SourcePdfRef:
    """源语料引用；root_path供离线调用回退，部署时由配置覆盖根目录。"""

    relative_path: str
    sha256: str
    size_bytes: int
    root_path: str

    def validate(self) -> None:
        _required_text(self.relative_path)
        _required_text(self.root_path)
        relative = PurePosixPath(self.relative_path)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in self.relative_path
                or PureWindowsPath(self.relative_path).drive or str(relative) == "."):
            raise DocumentValidationError("源PDF必须使用语料根目录内的相对路径")
        _integer(self.size_bytes, minimum=0)
        if (not isinstance(self.sha256, str) or len(self.sha256) != 64
                or any(c not in "0123456789abcdefABCDEF" for c in self.sha256)):
            raise DocumentValidationError("源PDF必须有合法的SHA256指纹")


@dataclass(frozen=True)
class BlockInfo:
    """同批建库中的元素身份、原页来源与解析标记。"""

    block_id: str
    document_id: str
    regions: tuple[SourceRegion, ...] = ()
    role: BlockRole = "unknown"
    native_ref: str | None = None
    segment_id: str | None = None
    reading_order: int | None = None
    issues: tuple[str, ...] = ()
    quality_state: Literal["usable", "uncertain", "excluded"] = "usable"
    quality_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelatedContext:
    """关联原文的ID；标题包含章节标题和图表题注，文本包含正文、表注等。"""

    text_ids: tuple[str, ...] = ()
    title_ids: tuple[str, ...] = ()
    layout_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TextBlock:
    info: BlockInfo
    text: str
    kind: Literal["text"] = field(default="text", init=False)


@dataclass(frozen=True)
class TableCell:
    """行列从0开始，结束位置不包含；合并单元格保存一次。"""

    row_start: int
    row_end: int
    column_start: int
    column_end: int
    text: str
    column_header: bool | None = None
    row_header: bool | None = None
    regions: tuple[SourceRegion, ...] = ()


@dataclass(frozen=True)
class TableBlock:
    info: BlockInfo
    row_count: int | None = None
    column_count: int | None = None
    cells: tuple[TableCell, ...] = ()
    asset: AssetRef | PdfCropRef | None = None
    context: RelatedContext = field(default_factory=RelatedContext)
    kind: Literal["table"] = field(default="table", init=False)

    @property
    def structure_uncertain(self) -> bool:
        """题注关联与少量原文字符差异不等于单元格关系未确认。"""
        if self.info.quality_state != "uncertain":
            return False
        reasons = set(self.info.quality_reasons)
        if "table_context_layout" not in reasons:
            return True
        return bool(reasons - {"table_context_layout", "table_native_text_difference", "table_preview_unavailable"})


@dataclass(frozen=True)
class OcrSpan:
    """可选OCR输出；坐标若存在，已转换至原PDF页面，非裁剪图像素坐标。"""

    text: str
    region: SourceRegion | None = None


@dataclass(frozen=True)
class FigureVision:
    """模型生成的图片解释，与原始OCR及图像分别保留。"""

    kind: str
    summary: str
    uncertainties: tuple[str, ...]
    model: str
    prompt_version: str
    input_asset_id: str
    response_asset: AssetRef
    context_digest: str | None = None


@dataclass(frozen=True)
class FigureContextLink:
    """关联文字的原始ID、关系与依据；版面关联不是语义真值。"""

    text_id: str
    relation: Literal["title", "legend_unit", "source", "note"]
    method: Literal["native", "layout"]


@dataclass(frozen=True)
class FigureContextView:
    """供视觉模型阅读的扩展裁图；原始图块资产不变。"""

    asset: AssetRef | PdfCropRef
    region: SourceRegion
    text_ids: tuple[str, ...] = ()
    boundary_text_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class FigureBlock:
    """图片解析框架：资产、原页位置、可选OCR及关联文本/标题。"""

    info: BlockInfo
    asset: AssetRef | PdfCropRef | None = None
    ocr_spans: tuple[OcrSpan, ...] = ()
    context: RelatedContext = field(default_factory=RelatedContext)
    vision: FigureVision | None = None
    context_links: tuple[FigureContextLink, ...] = ()
    context_view: FigureContextView | None = None
    kind: Literal["figure"] = field(default="figure", init=False)


DocumentBlock = TextBlock | TableBlock | FigureBlock

UnitPurpose = Literal["text", "table_overview", "table_rows", "figure", "navigation"]


@dataclass(frozen=True)
class RetrievalUnit:
    """派生检索表示；完整单元格与图像留在文档中。"""

    unit_id: str
    document_id: str
    block_ids: tuple[str, ...]
    content: str
    purpose: UnitPurpose
    source_pages: tuple[int, ...] = ()
    context: RelatedContext = field(default_factory=RelatedContext)
    context_source_pages: tuple[int, ...] = ()
    row_range: tuple[int, int] | None = None
    role: BlockRole = "unknown"
    asset_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProcessingIssue:
    block_id: str
    code: str
    message: str


@dataclass(frozen=True)
class ProcessingResult:
    document: ParsedDocument
    units: tuple[RetrievalUnit, ...]
    issues: tuple[ProcessingIssue, ...] = ()


@dataclass(frozen=True)
class ParsedDocument:
    """一份文档当前建库批次的原始证据；不管理新旧Chunk共存。"""

    document_id: str
    source_file: str
    parser_name: str
    blocks: tuple[DocumentBlock, ...] = ()
    page_count: int | None = None
    parser_version: str | None = None
    source_pdf: SourcePdfRef | None = None
    raw_parse_asset: AssetRef | None = None
    industry: str | None = None
    warnings: tuple[str, ...] = ()

    def validate(self) -> None:
        """核对结构与文内引用，不执行文件读取或判断解析语义正确率。"""
        for value in (self.document_id, self.source_file, self.parser_name):
            _required_text(value)
        if self.industry is not None:
            _required_text(self.industry)
        for warning in self.warnings:
            _text(warning)
        if self.page_count is not None:
            _integer(self.page_count, minimum=1)
        if self.source_pdf is not None:
            self.source_pdf.validate()
        for asset in (self.raw_parse_asset,):
            if asset is not None:
                _validate_asset(asset)
        by_id: dict[str, DocumentBlock] = {}
        for element in self.blocks:
            if not isinstance(element, (TextBlock, TableBlock, FigureBlock)):
                raise DocumentValidationError("不支持的证据类型")
            info = element.info
            _required_text(info.block_id)
            if info.block_id in by_id:
                raise DocumentValidationError("元素ID重复")
            if info.document_id != self.document_id:
                raise DocumentValidationError("元素属于其他文档")
            if info.role not in _ROLES:
                raise DocumentValidationError("未知文档角色")
            if info.quality_state not in {"usable", "uncertain", "excluded"}:
                raise DocumentValidationError("未知块质量状态")
            for reason in info.quality_reasons:
                _required_text(reason)
            if info.reading_order is not None:
                _integer(info.reading_order, minimum=0)
            for region in info.regions:
                _validate_region(region, self.page_count)
            owner_pages = {region.page for region in info.regions}
            if isinstance(element, TextBlock):
                _text(element.text)
            elif isinstance(element, TableBlock):
                _validate_table(element, self.page_count, owner_pages)
            else:
                if element.vision is not None:
                    vision = element.vision
                    if vision.kind not in {"chart", "diagram", "table", "photo", "logo", "decorative", "unknown"}:
                        raise DocumentValidationError("未知的视觉解释类型")
                    for value in (vision.model, vision.prompt_version, vision.input_asset_id):
                        _required_text(value)
                    _text(vision.summary)
                    for value in vision.uncertainties:
                        _required_text(value)
                    input_ids = {a.asset_id for a in (
                        element.asset, element.context_view.asset if element.context_view else None,
                    ) if a is not None}
                    if vision.input_asset_id not in input_ids:
                        raise DocumentValidationError("视觉解释与输入图像不一致")
                    _validate_asset(vision.response_asset)
                for span in element.ocr_spans:
                    _text(span.text)
                    if span.region is not None:
                        _validate_region(span.region, self.page_count, owner_pages)
                if element.context_view is not None:
                    view = element.context_view
                    _validate_asset(view.asset)
                    _validate_region(view.region, self.page_count, owner_pages)
                    if not view.asset.media_type.startswith("image/") or view.region.bbox is None:
                        raise DocumentValidationError("图表上下文视图缺少图像或坐标")
                    for region in info.regions:
                        if region.page != view.region.page or region.bbox is None:
                            continue
                        a, b = region.bbox, view.region.bbox
                        overlap = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
                        if overlap < .85 * (a[2] - a[0]) * (a[3] - a[1]):
                            raise DocumentValidationError("上下文视图未保留原图块主要区域")
                        if not view.boundary_text_ids and not (b[0] <= a[0] and b[1] <= a[1] and b[2] >= a[2] and b[3] >= a[3]):
                            raise DocumentValidationError("无边界依据时不能裁去原图区域")
            if (
                isinstance(element, (TableBlock, FigureBlock))
                and element.asset is not None
            ):
                _validate_asset(element.asset)
                if not element.asset.media_type.startswith("image/"):
                    raise DocumentValidationError("图表裁剪必须引用图像资产")
            if isinstance(element, (TableBlock, FigureBlock)):
                images = [(element.asset, None)]
                if isinstance(element, FigureBlock) and element.context_view is not None:
                    images.append((element.context_view.asset, element.context_view.region))
                for image, view_region in images:
                    if not isinstance(image, PdfCropRef):
                        continue
                    source = self.source_pdf
                    if (source is None or image.relative_path != source.relative_path
                            or image.source_sha256 != source.sha256
                            or image.source_size_bytes != source.size_bytes):
                        raise DocumentValidationError("裁剪引用与文档来源不一致")
                    regions = (view_region,) if view_region is not None else info.regions
                    if not any(r.page == image.page and r.bbox == image.bbox for r in regions):
                        raise DocumentValidationError("裁剪引用与图块坐标不一致")
            by_id[info.block_id] = element
        for element in self.blocks:
            if isinstance(element, (TableBlock, FigureBlock)):
                context_ids = set((*element.context.text_ids, *element.context.title_ids))
                if not set(element.context.layout_ids).issubset(context_ids):
                    raise DocumentValidationError("版面上下文必须引用已关联原文")
                for target_id in (
                    *element.context.text_ids,
                    *element.context.title_ids,
                ):
                    if not isinstance(by_id.get(target_id), TextBlock):
                        raise DocumentValidationError(
                            "关联文本/标题必须指向本文档已有的文本元素"
                        )
                    if target_id in element.context.layout_ids and not (
                        {r.page for r in by_id[target_id].info.regions}
                        & {r.page for r in element.info.regions}
                    ):
                        raise DocumentValidationError("版面上下文必须位于同页")
                if isinstance(element, FigureBlock):
                    ids = set((*element.context.text_ids, *element.context.title_ids))
                    seen = set()
                    for link in element.context_links:
                        if (link.text_id not in ids or link.relation not in {"title", "legend_unit", "source", "note"}
                                or link.method not in {"native", "layout"} or link.text_id in seen):
                            raise DocumentValidationError("图片上下文关系无效或重复")
                        seen.add(link.text_id)
                        if link.method == "layout":
                            target = by_id[link.text_id]
                            if not set(r.page for r in target.info.regions).intersection(r.page for r in element.info.regions):
                                raise DocumentValidationError("版面图文关联必须位于同页")
                    if element.context_view and not set(element.context_view.text_ids).issubset(ids):
                        raise DocumentValidationError("扩展视图引用了未关联的文字")
                    if element.context_view:
                        for identifier in element.context_view.boundary_text_ids:
                            target = by_id.get(identifier)
                            if (not isinstance(target, TextBlock) or not any(
                                r.page == element.context_view.region.page for r in target.info.regions
                            )):
                                raise DocumentValidationError("图表分栏边界缺少同页文字依据")

    def to_dict(self) -> dict:
        """生成可JSON保存的结构；kind鉴别字段保留，原始文本不改写。"""
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class DocumentParseResult:
    """结构化路由结果；运行诊断与原始文档内容分开。"""

    document: ParsedDocument
    ocr_policy: Literal["auto", "force", "disabled"]
    route_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def has_content(self) -> bool:
        return bool(self.document.blocks)


def _text(value: str) -> None:
    if not isinstance(value, str):
        raise DocumentValidationError("原文必须为字符串，不自动转换数值或缺失值")


def _required_text(value: str) -> None:
    _text(value)
    if not value.strip():
        raise DocumentValidationError("身份或来源字段不能为空")


def _integer(value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DocumentValidationError("页码、尺寸及行列位置必须是合法整数")


def _validate_region(
    region: SourceRegion,
    page_count: int | None,
    owner_pages: set[int] | None = None,
) -> None:
    _integer(region.page, minimum=1)
    if page_count is not None and region.page > page_count:
        raise DocumentValidationError("来源页超过原PDF页数")
    if owner_pages and region.page not in owner_pages:
        raise DocumentValidationError("单元格或OCR来源页不属于其所属图表")
    if region.bbox is None:
        return
    box = region.bbox
    if len(box) != 4 or any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or not 0 <= v <= 1
        for v in box
    ):
        raise DocumentValidationError("bbox必须包含四个0至1的有限数值")
    if not (box[0] < box[2] and box[1] < box[3]):
        raise DocumentValidationError("bbox必须具有正面积")


def _validate_asset(asset: AssetRef | PdfCropRef) -> None:
    if isinstance(asset, PdfCropRef):
        asset.validate()
        return
    for value in (asset.asset_id, asset.storage_key, asset.media_type):
        _required_text(value)
    if asset.sha256 is not None and (
        len(asset.sha256) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in asset.sha256)
    ):
        raise DocumentValidationError("资产sha256必须为64位十六进制值")
    for size in (asset.width_px, asset.height_px):
        if size is not None:
            _integer(size, minimum=1)


def _validate_table(
    table: TableBlock, page_count: int | None, owner_pages: set[int]
) -> None:
    for count in (table.row_count, table.column_count):
        if count is not None:
            _integer(count, minimum=1)
    events = []
    for index, cell in enumerate(table.cells):
        for position in (cell.row_start, cell.column_start):
            _integer(position, minimum=0)
        for end in (cell.row_end, cell.column_end):
            _integer(end, minimum=1)
        if cell.row_end <= cell.row_start or cell.column_end <= cell.column_start:
            raise DocumentValidationError("单元格跨度必须为正")
        if (table.row_count is not None and cell.row_end > table.row_count) or (
            table.column_count is not None and cell.column_end > table.column_count
        ):
            raise DocumentValidationError("单元格跨度超出表格边界")
        _text(cell.text)
        for flag in (cell.column_header, cell.row_header):
            if flag is not None and not isinstance(flag, bool):
                raise DocumentValidationError("表头标志只能为bool或None")
        for region in cell.regions:
            _validate_region(region, page_count, owner_pages)
        interval = (cell.column_start, cell.column_end, index)
        events.extend(((cell.row_start, 1, interval), (cell.row_end, 0, interval)))
    # 行扫描避免展开巨大的合并单元格；同一行先结束旧跨度，再加入新跨度。
    active: list[tuple[int, int, int]] = []
    for _, entering, interval in sorted(events):
        position = bisect_left(active, interval)
        if not entering:
            active.pop(position)
        else:
            if (position and active[position - 1][1] > interval[0]) or (
                position < len(active) and active[position][0] < interval[1]
            ):
                raise DocumentValidationError("单元格坐标重叠，不能覆盖已有关系")
            active.insert(position, interval)
