"""从PDF原生对象提取有界图片线索，不渲染、不请求模型、不写图像文件。"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json

from knowledge.ingestion.document_processing import FigureBlock, ParsedDocument, TextBlock

from .document_support import fitz_region


_PREFIX = "figure_signal:"


def _area(box) -> float:
    return max(0., box[2]-box[0]) * max(0., box[3]-box[1])


def _intersection(left, right) -> float:
    return _area((max(left[0], right[0]), max(left[1], right[1]),
                  min(left[2], right[2]), min(left[3], right[3])))


def _vector_digest(paths: list) -> str | None:
    if not paths or len(paths) > 4 or sum(len(p["items"]) for p in paths) > 512:
        return None
    rectangles = [p["rect"] for p in paths]
    x0, y0 = min(r.x0 for r in rectangles), min(r.y0 for r in rectangles)
    width = max(r.x1 for r in rectangles) - x0
    height = max(r.y1 for r in rectangles) - y0
    if width <= 0 or height <= 0:
        return None
    records = []
    for path in paths:
        items = []
        for item in path["items"]:
            encoded = [item[0]]
            for value in item[1:]:
                if hasattr(value, "x") and hasattr(value, "y"):
                    encoded.append([round((value.x-x0)/width, 2), round((value.y-y0)/height, 2)])
                elif hasattr(value, "x0") and hasattr(value, "y0"):
                    encoded.append([round((value.x0-x0)/width, 2), round((value.y0-y0)/height, 2),
                                    round((value.x1-x0)/width, 2), round((value.y1-y0)/height, 2)])
                elif isinstance(value, (int, float)):
                    encoded.append(round(value, 2))
                else:
                    return None
            items.append(encoded)
        records.append([path.get("fill"), path.get("color"), items])
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def annotate_pdf_figure_signals(document: ParsedDocument, pdf) -> ParsedDocument:
    """图片指纹只用于跨页重复判定；简单路径也须通过业务文字保护。"""
    pages = {}
    for block in document.blocks:
        if (isinstance(block, FigureBlock) and len(block.info.regions) == 1
                and block.info.regions[0].bbox and block.info.quality_state != "excluded"
                and block.info.role not in {"furniture", "toc"}):
            pages.setdefault(block.info.regions[0].page, []).append(block)
    facts = {}
    for number, figures in pages.items():
        page = pdf[number-1]
        images = [(fitz_region(page, number, item["bbox"]).bbox, item["digest"])
                  for item in page.get_image_info(hashes=True)]
        drawings = [(fitz_region(page, number, path["rect"]).bbox, path) for path in page.get_drawings()]
        texts = [r.bbox for b in document.blocks if isinstance(b, TextBlock) and b.text.strip()
                 and b.info.quality_state != "excluded" for r in b.info.regions
                 if r.page == number and r.bbox]
        for figure in figures:
            box = figure.info.regions[0].bbox
            size = _area(box)
            hints = []
            matches = [(r, digest) for r, digest in images if r and .6 <= _area(r)/size <= 1.8
                       and _intersection(box, r) >= .85 * min(size, _area(r))]
            if len(matches) == 1:
                hints.append("raster:" + hashlib.sha256(matches[0][1]).hexdigest())
            # 只处理独立、无文字的小型单路径图元。含图文的大图和多扇区饼图不适用。
            padded = (box[0]-.008, box[1]-.008, box[2]+.008, box[3]+.008)
            if (size <= .015 and not any(s.text.strip() for s in figure.ocr_spans)
                    and not any(_intersection(padded, r) >= .5 * _area(r) for r in texts)):
                paths = [path for r, path in drawings if r and .5 <= _area(r)/size <= 1.8
                         and _intersection(box, r) >= .85 * min(size, _area(r))]
                # 独立矩形也可能是统计柱，不能仅按小、无文字或重复删除。
                only_rectangles = bool(paths) and all(item[0] == "re" for p in paths for item in p["items"])
                digest = None if only_rectangles else _vector_digest(paths)
                if digest:
                    hints.append("vector:" + digest)
                items = paths[0]["items"] if len(paths) == 1 else []
                ellipse = len(items) == 4 and all(item[0] == "c" for item in items)
                polygon = (3 <= len(items) <= 12 and all(item[0] == "l" for item in items)
                           and any(abs(item[1].x-item[2].x) > .01 and abs(item[1].y-item[2].y) > .01 for item in items))
                if len(paths) == 1 and paths[0].get("fill") is not None and (ellipse or polygon):
                    hints.append("single_vector")
            facts[figure.info.block_id] = tuple(_PREFIX + hint for hint in hints)
    blocks = []
    for block in document.blocks:
        if isinstance(block, FigureBlock):
            issues = tuple(i for i in block.info.issues if not i.startswith(_PREFIX))
            issues += facts.get(block.info.block_id, ())
            block = replace(block, info=replace(block.info, issues=issues))
        blocks.append(block)
    return replace(document, blocks=tuple(blocks))
