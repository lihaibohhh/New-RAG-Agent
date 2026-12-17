"""本地文档与资产保存；目录显式注入，不连接正式索引或数据库。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from knowledge.foundation.document_artifacts import document_path, read_document, write_atomic
from knowledge.foundation.pdf_images import PdfCropRef, render_pdf_crop

from .contracts import (
    AssetRef,
    BlockInfo,
    DocumentValidationError,
    FigureBlock,
    FigureContextLink,
    FigureContextView,
    FigureVision,
    OcrSpan,
    ParsedDocument,
    RelatedContext,
    SourceRegion,
    SourcePdfRef,
    TableBlock,
    TableCell,
    TextBlock,
)


_SUFFIXES = {
    "application/json": ".json",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/tiff": ".tiff",
    "image/svg+xml": ".svg",
}


class JsonDocumentStore:
    """每份文档一个JSON、资产按内容哈希保存；读回仍为类型化文档。"""

    def __init__(
        self, root: str | Path, *, source_root: str | Path | None = None,
        defer_images: bool = False,
    ) -> None:
        self.root = Path(root).resolve()
        self.source_root = Path(source_root).resolve() if source_root is not None else None
        self.defer_images = defer_images
        self._source_references: dict[str, SourcePdfRef] = {}

    def reference_source_pdf(
        self, path: str | Path, *, source_root: str | Path | None = None,
    ) -> SourcePdfRef:
        """记录源文件位置和指纹，不将PDF复制到证据目录。"""
        path = Path(path).resolve()
        root = self.source_root or (Path(source_root).resolve() if source_root else path.parent)
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise DocumentValidationError("源PDF不存在或格式无效")
        if not path.is_relative_to(root):
            raise DocumentValidationError("源PDF路径超出语料根目录")
        digest, size = self._file_digest(path)
        reference = SourcePdfRef(path.relative_to(root).as_posix(), digest, size, str(root))
        reference.validate()
        self._source_references[str(path)] = reference
        return reference

    def reference_crop(self, path: str, page: int, bbox: tuple) -> PdfCropRef:
        """复用本次解析已登记的源指纹，不逐图重新读取整篇PDF。"""
        source = self._source_references.get(str(Path(path).resolve()))
        if source is None:
            source = self.reference_source_pdf(path)
        result = PdfCropRef(source.relative_path, source.sha256, source.size_bytes,
                            source.root_path, page, tuple(bbox))
        result.validate()
        return result

    @staticmethod
    def _file_digest(path: Path) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
        return digest.hexdigest(), size

    def resolve_source_pdf(self, reference: SourcePdfRef) -> Path:
        reference.validate()
        root = self.source_root or Path(reference.root_path).resolve()
        path = (root / reference.relative_path).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".pdf":
            raise DocumentValidationError("源PDF路径超出语料根目录或格式无效")
        if not path.is_file():
            raise DocumentValidationError("源PDF不存在，无法回查原始证据")
        if path.stat().st_size != reference.size_bytes:
            raise DocumentValidationError("源PDF大小已变化，不能作为原始证据")
        digest, size = self._file_digest(path)
        if digest.lower() != reference.sha256.lower() or size != reference.size_bytes:
            raise DocumentValidationError("源PDF内容哈希已变化，不能作为原始证据")
        return path

    def save(self, document: ParsedDocument) -> Path:
        payload = json.dumps(
            document.to_dict(), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        path = self._document_path(document.document_id)
        self._write_atomic(path, payload)
        return path

    def load(self, document_id: str) -> ParsedDocument:
        data = read_document(self.root, document_id)
        document = _decode_document(data)
        if document.document_id != document_id:
            raise DocumentValidationError("保存的文档身份与读取目标不一致")
        return document

    def save_quality_audit(self, document_id: str, payload: dict) -> None:
        path = self.root / "quality" / self._document_path(document_id).name
        self._write_atomic(path, json.dumps(
            {**payload, "document_id": document_id}, ensure_ascii=False, allow_nan=False
        ).encode("utf-8"))

    def load_quality_audit(self, document_id: str) -> dict:
        path = self.root / "quality" / self._document_path(document_id).name
        if not path.exists():
            return {"document_id": document_id, "attempts": []}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("document_id") != document_id:
            raise DocumentValidationError("质量审计文档身份不匹配")
        return payload

    def save_asset(
        self,
        data: bytes,
        *,
        media_type: str,
        width_px: int | None = None,
        height_px: int | None = None,
    ) -> AssetRef:
        """保存调用方提供的字节；不执行图像解析、OCR或模型调用。"""
        if media_type not in _SUFFIXES:
            raise ValueError("不支持的资产媒体类型")
        digest = hashlib.sha256(data).hexdigest()
        asset = AssetRef(
            digest,
            f"assets/{digest}{_SUFFIXES[media_type]}",
            media_type,
            sha256=digest,
            width_px=width_px,
            height_px=height_px,
        )
        # 复用契约校验尺寸和引用格式，不在保存后才发现元数据不合法。
        asset.validate()
        path = self._asset_path(asset)
        if not path.exists():
            self._write_atomic(path, data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise DocumentValidationError("已有资产内容与哈希不符")
        return asset

    def load_asset(self, asset: AssetRef | PdfCropRef) -> bytes:
        if isinstance(asset, PdfCropRef):
            return render_pdf_crop(asset, source_root=self.source_root)
        data = self._asset_path(asset).read_bytes()
        if (
            asset.sha256 is not None
            and hashlib.sha256(data).hexdigest().lower() != asset.sha256.lower()
        ):
            raise DocumentValidationError("资产内容与哈希不符")
        return data

    def _document_path(self, document_id: str) -> Path:
        if not isinstance(document_id, str) or not document_id.strip():
            raise DocumentValidationError("文档ID不能为空")
        return document_path(self.root, document_id)

    def _asset_path(self, asset: AssetRef) -> Path:
        path = (self.root / asset.storage_key).resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise DocumentValidationError("资产路径超出本存储目录")
        return path

    _write_atomic = staticmethod(write_atomic)


def _regions(items: list) -> tuple[SourceRegion, ...]:
    return tuple(
        SourceRegion(
            item["page"], tuple(item["bbox"]) if item.get("bbox") is not None else None
        )
        for item in items
    )


def _asset(item: dict | None) -> AssetRef | PdfCropRef | None:
    if item is not None and item.get("kind") == "pdf_crop_v1":
        return PdfCropRef.from_dict(item)
    return AssetRef(**item) if item is not None else None


def _decode_document(data: dict) -> ParsedDocument:
    blocks = []
    for item in data["blocks"]:
        if item["kind"] not in {"text", "table", "figure"}:
            raise DocumentValidationError("未知的保存文档块类型")
        info_data = {
            **item["info"],
            "regions": _regions(item["info"]["regions"]),
            "issues": tuple(item["info"]["issues"]),
            "quality_reasons": tuple(item["info"].get("quality_reasons", ())),
        }
        info = BlockInfo(**info_data)
        if item["kind"] == "text":
            block = TextBlock(info, item["text"])
        else:
            context = RelatedContext(
                tuple(item["context"]["text_ids"]), tuple(item["context"]["title_ids"]),
                tuple(item["context"].get("layout_ids", ())),
            )
            if item["kind"] == "table":
                cells = tuple(
                    TableCell(**{**cell, "regions": _regions(cell["regions"])})
                    for cell in item["cells"]
                )
                block = TableBlock(
                    info,
                    item["row_count"],
                    item["column_count"],
                    cells,
                    _asset(item["asset"]),
                    context,
                )
            elif item["kind"] == "figure":
                spans = tuple(
                    OcrSpan(
                        span["text"],
                        _regions([span["region"]])[0]
                        if span["region"] is not None
                        else None,
                    )
                    for span in item["ocr_spans"]
                )
                vision = item.get("vision")
                annotation = FigureVision(
                    **{**vision, "uncertainties": tuple(vision["uncertainties"]),
                       "response_asset": _asset(vision["response_asset"])},
                ) if vision is not None else None
                view = item.get("context_view")
                context_view = FigureContextView(
                    _asset(view["asset"]), _regions([view["region"]])[0], tuple(view["text_ids"]),
                    tuple(view.get("boundary_text_ids", ())),
                ) if view else None
                block = FigureBlock(info, _asset(item["asset"]), spans, context, annotation,
                                    tuple(FigureContextLink(**link) for link in item.get("context_links", ())),
                                    context_view)
            else:
                raise DocumentValidationError("未知的保存文档块类型")
        blocks.append(block)
    document = ParsedDocument(
        **{
            key: value
            for key, value in data.items()
            if key not in {"blocks", "source_pdf", "raw_parse_asset", "warnings"}
        },
        blocks=tuple(blocks),
        source_pdf=SourcePdfRef(**data["source_pdf"]) if data.get("source_pdf") else None,
        raw_parse_asset=_asset(data["raw_parse_asset"]),
        warnings=tuple(data.get("warnings", ())),
    )
    document.validate()
    return document
