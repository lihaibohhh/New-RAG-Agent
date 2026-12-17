"""保守标记研报非事实文本；保留原文、角色和坐标，只抑制检索入口。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math
import re
import unicodedata

from .contracts import DocumentBlock, FigureBlock, ParsedDocument, TableBlock, TextBlock
from .figure_policy import NOISE_PREFIX


_PREFIX = "retrieval_noise:"
_REASONS = {"contact", "contact_neighbor", "administrative_section", "report_label", "repeated_margin"}
_SECTION = re.compile(
    r"(?:.{0,12}证券)?(?:免责声明|重要声明|法律声明|分析师声明|分析师承诺|分析师简介|"
    r"研究助理简介|评级说明|投资评级说明|投资评级标准|投资建议的评级标准|行业评级体系|公司评级体系|机构销售团队|"
    r"研究团队简介|联系我们)|本公司具备证券投资咨询业务资格的说明"
)
_REPORT_LABELS = {"行业周报", "行业报告", "行业研究", "证券研究报告", "行业研究●证券研究报告", "公司研究"}
_CONTACT = re.compile(
    r"^\s*[·•◆]?\s*(?:(?:(?:SAC|SFC)\s*)?执业(?:证书|证)?(?:编号|号)|联系(?:人|电话|邮箱)|电话|传真|邮箱|"
    r"电子邮件|办公地址|邮政编码|邮编|E-?mail|Tel)\s*[:：]|"
    r"^[\u4e00-\u9fff]{0,8}(?:分析师|研究助理|报告作者|联系人)(?:\s*[:：]\s*[\u4e00-\u9fff]{2,4})?$",
    re.I,
)
_VALUE = re.compile(r"(?:S\d{10,14}|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|\+?\d{2,4}[-－]\d{7,9})", re.I)
_NAME = re.compile(r"[:：]?[\u4e00-\u9fff]{2,4}")
_CAPTION = re.compile(r"\s*(?:图(?:表)?|表|Figure|Table)\s*(?:\d+\s*)?[:：.]", re.I)
_CONTENT_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*[、.． )]|[一二三四五六七八九十]+[、.])")
_ADMIN_SUBHEADINGS = {"股票评级", "行业评级", "公司投资评级", "行业投资评级"}


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).strip("·•:：。")


def suppression_reason(block: DocumentBlock) -> str | None:
    if isinstance(block, FigureBlock):
        return next((i[len(NOISE_PREFIX):] for i in block.info.issues if i.startswith(NOISE_PREFIX)), None)
    if isinstance(block, TextBlock):
        return next((i[len(_PREFIX):] for i in block.info.issues
                     if i.startswith(_PREFIX) and i[len(_PREFIX):] in _REASONS), None)
    return None


def noise_only(document: ParsedDocument) -> bool:
    return bool(document.blocks) and any(suppression_reason(b) for b in document.blocks) and all(
        b.info.quality_state != "excluded" and (b.info.role in {"toc", "furniture"} or suppression_reason(b))
        for b in document.blocks
    )


def _region(block: DocumentBlock):
    regions = block.info.regions
    return regions[0] if len(regions) == 1 and regions[0].bbox else None


def chart_text_ids(document: ParsedDocument) -> set[str]:
    """题注、章节、图例和图内文字不能作为独立噪声删除。"""
    protected = set()
    owners = [b for b in document.blocks if isinstance(b, (TableBlock, FigureBlock))
              and b.info.quality_state != "excluded" and b.info.role not in {"toc", "furniture"}]
    regions = defaultdict(list)
    for owner in owners:
        protected.update((*owner.context.title_ids, *owner.context.text_ids))
        for region in owner.info.regions:
            if region.bbox:
                regions[region.page].append(region.bbox)
    for block in document.blocks:
        if not isinstance(block, TextBlock):
            continue
        if block.info.role == "caption" or _CAPTION.match(block.text):
            protected.add(block.info.block_id)
        region = _region(block)
        if region is None:
            continue
        x0, y0, x1, y1 = region.bbox
        for a, b, c, d in regions[region.page]:
            overlap = max(0., min(x1, c) - max(x0, a)) * max(0., min(y1, d) - max(y0, b))
            if overlap >= .6 * (x1 - x0) * (y1 - y0):
                protected.add(block.info.block_id)
                break
    return protected


def annotate_noise(document: ParsedDocument) -> ParsedDocument:
    """只标记高置信非事实文本；每次由当前原文重算，保持幂等。"""
    document.validate()
    protected = chart_text_ids(document)
    reasons: dict[str, str] = {}
    pages = defaultdict(list)
    repeated = defaultdict(list)
    for block in document.blocks:
        region = _region(block)
        if region:
            pages[region.page].append(block)
        if (not isinstance(block, TextBlock) or block.info.block_id in protected
                or block.info.role in {"furniture", "toc"} or block.info.quality_state == "excluded"):
            continue
        text = _flat(block.text)
        if text in _REPORT_LABELS:
            reasons[block.info.block_id] = "report_label"
        if len(text) <= 180 and (_CONTACT.search(block.text) or _VALUE.fullmatch(text)):
            reasons[block.info.block_id] = "contact"
        if region and 0 < len(text) <= 80:
            x0, y0, _, y1 = region.bbox
            band = "top" if y1 <= .08 else ("bottom" if y0 >= .92 else "")
            if band:
                repeated[(re.sub(r"\d+", "#", text), band, round(x0, 1))].append(block)
    for blocks in repeated.values():
        if len({_region(b).page for b in blocks}) >= max(3, math.ceil((document.page_count or len(pages)) * .5)):
            reasons.update((b.info.block_id, "repeated_margin") for b in blocks)
    for blocks in pages.values():
        active = ""
        for block in blocks:
            if not isinstance(block, TextBlock) or block.info.quality_state == "excluded":
                active = ""
                continue
            text = _flat(block.text)
            if block.info.role in {"toc", "furniture"}:
                continue
            if block.info.block_id in protected:
                active = ""
                continue
            if len(text) <= 45 and _SECTION.fullmatch(text):
                active = "people" if re.search(r"简介|销售团队", text) else "section"
            elif active and ("风险提示" in text[:10] or _CONTENT_HEADING.match(text)
                             or block.info.role == "heading" and not (
                                 text in _ADMIN_SUBHEADINGS or active == "people" and _NAME.fullmatch(text))):
                active = ""
            if active:
                reasons[block.info.block_id] = "administrative_section"
        # 作者标签与姓名常在同一行的不同块中，不能只删除标签而留下姓名。
        seeds = [b for b in blocks if reasons.get(b.info.block_id) == "contact"
                 and re.search(r"分析师|研究助理|报告作者|联系人", b.text)]
        for seed in seeds:
            sr = _region(seed)
            for block in blocks:
                if (not isinstance(block, TextBlock) or block.info.block_id in protected
                        or block.info.role in {"toc", "furniture"} or block.info.quality_state == "excluded"
                        or not _NAME.fullmatch(_flat(block.text))):
                    continue
                region = _region(block)
                a, b, c, d = sr.bbox
                x0, y0, x1, y1 = region.bbox
                if (abs((y0 + y1 - b - d) / 2) <= .015 and min(abs(x0 - c), abs(a - x1)) <= .35
                        or 0 <= y0 - d <= .025 and max(a, x0) < min(c, x1)):
                    reasons.setdefault(block.info.block_id, "contact_neighbor")
    blocks = []
    for block in document.blocks:
        issues = tuple(i for i in block.info.issues if not i.startswith(_PREFIX))
        reason = reasons.get(block.info.block_id)
        if reason:
            issues += (_PREFIX + reason,)
        blocks.append(replace(block, info=replace(block.info, issues=issues)))
    return replace(document, blocks=tuple(blocks))
