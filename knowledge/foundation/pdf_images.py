"""建库与证据回取共用的 PDF 裁剪引用和有界单页渲染。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath


@dataclass(frozen=True)
class PdfCropRef:
    """可重建的图像引用；坐标为可见页面左上角原点的归一化范围。"""

    relative_path: str
    source_sha256: str
    source_size_bytes: int
    root_path: str
    page: int
    bbox: tuple[float, float, float, float]
    kind: str = field(default="pdf_crop_v1", init=False)

    @property
    def asset_id(self) -> str:
        payload = asdict(self)
        payload.pop("root_path")
        return "pdfcrop_" + hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()

    @property
    def media_type(self) -> str:
        return "image/png"

    def validate(self) -> None:
        relative = PurePosixPath(self.relative_path)
        if (not self.relative_path or relative.is_absolute() or ".." in relative.parts
                or "\\" in self.relative_path or PureWindowsPath(self.relative_path).drive
                or relative.suffix.lower() != ".pdf" or not self.root_path):
            raise ValueError("PDF裁剪来源路径无效")
        if (len(self.source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.source_sha256)):
            raise ValueError("PDF裁剪来源指纹无效")
        if (type(self.page) is not int or self.page < 1
                or type(self.source_size_bytes) is not int or self.source_size_bytes < 0):
            raise ValueError("PDF裁剪页码或来源大小无效")
        if (len(self.bbox) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or not 0 <= v <= 1 for v in self.bbox)
                or self.bbox[0] >= self.bbox[2] or self.bbox[1] >= self.bbox[3]):
            raise ValueError("PDF裁剪坐标无效")

    @classmethod
    def from_dict(cls, payload: dict) -> PdfCropRef:
        if payload.get("kind") != "pdf_crop_v1":
            raise ValueError("PDF裁剪引用版本无效")
        return cls(**{**{k: v for k, v in payload.items() if k != "kind"},
                      "bbox": tuple(payload["bbox"])})


def source_path(reference: PdfCropRef, source_root: str | Path | None = None) -> Path:
    reference.validate()
    root = Path(source_root or reference.root_path).resolve()
    path = (root / reference.relative_path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("PDF来源不存在或超出语料目录")
    if path.stat().st_size != reference.source_size_bytes:
        raise ValueError("PDF来源大小已变化")
    return path


def verify_source(reference: PdfCropRef, source_root: str | Path | None = None) -> None:
    """缓存命中前也验证原文件，防止同名覆盖后继续返回旧证据。"""
    path = source_path(reference, source_root)
    if reference.source_size_bytes > 128 * 1024 * 1024:
        raise ValueError("PDF来源超过按需渲染大小上限")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    if digest.hexdigest() != reference.source_sha256:
        raise ValueError("PDF来源指纹已变化")


def render_pdf_crop(
    reference: PdfCropRef, *, source_root: str | Path | None = None,
    dpi: int = 144, max_edge: int = 2400, max_pixels: int = 6_000_000,
    max_bytes: int = 8 * 1024 * 1024,
) -> bytes:
    """直接渲染目标页区域；在分配位图前约束像素，返回值不落盘。"""
    import fitz

    path = source_path(reference, source_root)
    # 使用同一份已校验字节渲染，避免校验后文件被替换的竞态。
    if reference.source_size_bytes > 128 * 1024 * 1024:
        raise ValueError("PDF来源超过按需渲染大小上限")
    with path.open("rb") as stream:
        raw = stream.read(128 * 1024 * 1024 + 1)
    if len(raw) != reference.source_size_bytes or hashlib.sha256(raw).hexdigest() != reference.source_sha256:
        raise ValueError("PDF来源指纹已变化")
    with fitz.open(stream=raw, filetype="pdf") as pdf:
        if reference.page > len(pdf):
            raise ValueError("PDF裁剪页码越界")
        page = pdf[reference.page - 1]
        x0, y0, x1, y1 = reference.bbox
        rect = page.rect
        clip = fitz.Rect(rect.x0 + x0 * rect.width, rect.y0 + y0 * rect.height,
                         rect.x0 + x1 * rect.width, rect.y0 + y1 * rect.height)
        scale = min(dpi / 72, (max_edge - 2) / max(clip.width, clip.height),
                    math.sqrt(max_pixels / (clip.width * clip.height)) * .99)
        if scale <= 0 or (math.ceil(clip.width * scale) + 1) * (math.ceil(clip.height * scale) + 1) > max_pixels:
            raise ValueError("PDF裁剪像素预算不足")
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
        if not pixmap.width or not pixmap.height or pixmap.width * pixmap.height > max_pixels:
            raise ValueError("PDF裁剪像素无效")
        output = pixmap.tobytes("png")
        if len(output) > max_bytes:
            raise ValueError("PDF裁剪图片超过大小上限")
        return output


def _main() -> None:
    """供在线异步调用方启动独立渲染进程；stdout 仅返回 PNG。"""
    import sys

    payload = json.loads(sys.stdin.buffer.read(64 * 1024))
    reference = PdfCropRef.from_dict(payload.pop("reference"))
    sys.stdout.buffer.write(render_pdf_crop(reference, **payload))


if __name__ == "__main__":
    _main()
