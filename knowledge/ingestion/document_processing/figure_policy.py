"""仅用已有文字和坐标筛选图片；不渲染、不请求模型、不删除原始证据。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import re
import unicodedata
from typing import Literal

from knowledge.foundation.document_artifacts import FIGURE_NOISE_PREFIX

from .contracts import FigureBlock, ParsedDocument, TextBlock


POLICY_VERSION = "figure-selection-v2"
NOISE_PREFIX = FIGURE_NOISE_PREFIX
_CAPTION = re.compile(r"^\s*(?:图(?:表)?|figure)\s*(?:\d+\s*[:：.、]?|[:：])\s*", re.I)
_LETTERS = re.compile(r"[a-zA-Z\u4e00-\u9fff]")
_GENERIC = re.compile(r"^(?:[a-z]图标题|行业趋势|技术架构|系统架构|整体架构|业务流程|发展历程|示意图|流程图|架构图|图片|图示|趋势图)$", re.I)
_MARKER = re.compile(r"^(?:公司|企业|机构|品牌)?(?:logo|标志|标识)$|^(?:二维码|扫码关注|扫描二维码|扫码下载|扫码关注公众号)$", re.I)
_METRIC = re.compile(r"同比|环比|占比|增速|收入|利润|销量|规模|渗透率|产量|收益|指数|亿元|万台|百分比|%|左轴|右轴")
_TOPIC = re.compile(
    r"同比|环比|占比|增速|收入|利润|销量|规模|渗透率|产量|收益|指数|流程|架构|系统|平台|业务|产品|需求|"
    r"供给|市场|成本|创新|增长|零售|电商|(?i:\b(?:GDP|CPI|revenue|profit|sales|market)\b)"
)
_SOURCE = re.compile(r"^\s*(?:(?:数据|资料|信息|图片|图表)\s*)?来源\s*[:：]")
_NAMED_METRIC = re.compile(r"GDP|CPI|GMV|ROI|ROE|EBITDA", re.I)


@dataclass(frozen=True)
class FigureDecision:
    block_id: str
    action: Literal["noise", "original_text", "enhance", "defer", "ineligible"]
    reason: str
    priority: int = 0


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).strip("：:。·")


def _letters(text: str) -> str:
    return "".join(_LETTERS.findall(text))


def _texts(figure: FigureBlock, by_id: dict) -> tuple[str, str, str]:
    titles, body = [], []
    title_links = {link.text_id for link in figure.context_links if link.relation == "title"}
    for identifier in dict.fromkeys((*figure.context.title_ids, *figure.context.text_ids)):
        text = by_id.get(identifier)
        if (not isinstance(text, TextBlock) or text.info.quality_state != "usable"
                or text.info.role in {"furniture", "toc"}
                or any(i.startswith("retrieval_noise:") for i in text.info.issues)
                or _SOURCE.match(text.text)):
            continue
        # 共享章节和版面推导的正文不能单独证明图内信息已经充分。
        if identifier in figure.context.title_ids and (
            identifier in title_links or text.info.role != "heading" or identifier not in figure.context.layout_ids
        ):
            titles.append(_CAPTION.sub("", text.text).strip())
        elif identifier not in figure.context.layout_ids:
            body.append(text.text)
    return "\n".join(titles), "\n".join(body), "\n".join(s.text for s in figure.ocr_spans)


def _margin(block: FigureBlock) -> str:
    if len(block.info.regions) != 1 or not block.info.regions[0].bbox:
        return ""
    x0, y0, x1, y1 = block.info.regions[0].bbox
    if (x1-x0)*(y1-y0) > .025:
        return ""
    return "top" if (y0+y1)/2 <= .10 else ("bottom" if (y0+y1)/2 >= .90 else "")


def figure_decisions(document: ParsedDocument) -> tuple[FigureDecision, ...]:
    """强噪声才抑制；原文足够则不付费；主题不明时保留而暂缓增强。"""
    by_id = {b.info.block_id: b for b in document.blocks}
    figures = [b for b in document.blocks if isinstance(b, FigureBlock)]
    text = {b.info.block_id: _texts(b, by_id) for b in figures}
    # 前置拦截时版面题注可能还没有关联；邻近业务题注也应阻止硬过滤。
    protected = set()
    captions = defaultdict(list)
    for candidate in document.blocks:
        if (isinstance(candidate, TextBlock)
                and (candidate.info.role == "caption" or _CAPTION.match(candidate.text))
                and candidate.info.quality_state == "usable"
                and not _SOURCE.match(candidate.text)
                and not _MARKER.fullmatch(_flat(_CAPTION.sub("", candidate.text)))):
            for region in candidate.info.regions:
                if region.bbox:
                    captions[region.page].append(region.bbox)
    for block in figures:
        for region in block.info.regions:
            if not region.bbox:
                continue
            x0, y0, x1, y1 = region.bbox
            for a, b, c, d in captions[region.page]:
                if max(a, x0) < min(c, x1) and max(y0-d, b-y1, 0) <= .06:
                    protected.add(block.info.block_id)
    repeated = defaultdict(list)
    raster = defaultdict(list)
    vector = defaultdict(list)
    for block in figures:
        title, body, ocr = text[block.info.block_id]
        if (block.info.role in {"furniture", "toc"} or block.info.quality_state == "excluded"
                or len(block.info.regions) != 1 or not block.info.regions[0].bbox or title or body
                or block.info.block_id in protected):
            continue
        region = block.info.regions[0]
        x0, y0, x1, y1 = region.bbox
        signature = _flat(ocr)
        band = _margin(block)
        for issue in block.info.issues:
            if band and issue.startswith("figure_signal:raster:") and not _METRIC.search(signature):
                raster[(issue, band, round(x0, 1))].append(block)
            if issue.startswith("figure_signal:vector:") and not signature and (x1-x0)*(y1-y0) <= .015:
                vector[issue].append(block)
        if (band and (x1-x0)*(y1-y0) <= .025 and 2 <= len(signature) <= 60
                and len(_letters(signature)) >= 2 and not _METRIC.search(signature)):
            repeated[(signature, band, round(x0, 1))].append(block)
    margin_ids = {b.info.block_id for group in repeated.values()
                  if len({b.info.regions[0].page for b in group}) >= 3 for b in group}
    raster_ids = {b.info.block_id for group in raster.values()
                  if len({b.info.regions[0].page for b in group}) >= 3 for b in group}
    vector_ids = {b.info.block_id for group in vector.values()
                  if len({b.info.regions[0].page for b in group}) >= 3 for b in group}
    decisions = []
    for block in figures:
        identifier = block.info.block_id
        title, body, ocr = text[identifier]
        numbers = re.findall(r"\d+(?:\.\d+)?", ocr)
        title, body, ocr = _flat(title), _flat(body), _flat(ocr)
        business_title = bool(title and not _MARKER.fullmatch(title))
        labelled_axes = len(re.findall(r"数量|金额|占比|同比|收益率|渗透率", ocr))
        quantitative_ocr = len(numbers) >= 2 and bool(_METRIC.search(ocr))
        paid_title = business_title and bool(_GENERIC.fullmatch(title) or _TOPIC.search(title))
        if block.info.role in {"furniture", "toc"} or block.info.quality_state == "excluded":
            decision = FigureDecision(identifier, "ineligible", "role_or_quality")
        elif (not business_title and not body and identifier not in protected
              and (title or ocr) and all(not t or _MARKER.fullmatch(t) for t in (title, ocr))):
            decision = FigureDecision(identifier, "noise", "explicit_non_content")
        elif identifier in margin_ids:
            decision = FigureDecision(identifier, "noise", "repeated_margin")
        elif identifier in raster_ids:
            decision = FigureDecision(identifier, "noise", "repeated_pdf_image")
        elif identifier in vector_ids:
            decision = FigureDecision(identifier, "noise", "repeated_vector_decoration")
        elif ("figure_signal:single_vector" in block.info.issues and not business_title and not body
              and not ocr and identifier not in protected):
            decision = FigureDecision(identifier, "noise", "isolated_vector_decoration")
        elif block.asset is None:
            decision = FigureDecision(identifier, "ineligible", "missing_asset")
        elif _margin(block) and not business_title and not body and identifier not in protected:
            decision = FigureDecision(identifier, "defer", "unconfirmed_margin")
        elif ((len(_letters(title)) >= 8 and not _GENERIC.fullmatch(title))
              or len(_letters(title)) >= 4 and _NAMED_METRIC.search(title)
              or business_title and len(_letters(ocr)) >= 12 and len(set(_letters(ocr).lower())) >= 8
              or not title and labelled_axes >= 2 and len(numbers) >= 2 and len(_letters(ocr)) >= 8
              or len(_letters(ocr)) >= 24 and len(set(_letters(ocr).lower())) >= 8
              or _GENERIC.fullmatch(title) and len(_letters(ocr)) >= 16 and len(set(_letters(ocr).lower())) >= 8
              or len(_letters(body)) >= 60):
            decision = FigureDecision(identifier, "original_text", "search_text_sufficient")
        elif paid_title or quantitative_ocr and _TOPIC.search(ocr) or len(_letters(body)) >= 8:
            # 原生正文引用优先，其次是弱图题。尺寸和OCR为空不作为噪声依据。
            priority = (3 if len(_letters(body)) >= 8 else 2 if business_title else 1)
            if re.search(r"\d\s*(?:%|％|亿元|万元|万台)", ocr) and (business_title or _TOPIC.search(ocr)):
                priority = 4
            decision = FigureDecision(identifier, "enhance", "topic_with_text_gap", priority)
        else:
            decision = FigureDecision(identifier, "defer", "topic_unconfirmed")
        decisions.append(decision)
    return tuple(decisions)


def annotate_figure_noise(document: ParsedDocument) -> ParsedDocument:
    reasons = {d.block_id: d.reason for d in figure_decisions(document) if d.action == "noise"}
    blocks = []
    for block in document.blocks:
        if isinstance(block, FigureBlock):
            issues = tuple(i for i in block.info.issues if not i.startswith(NOISE_PREFIX))
            if block.info.block_id in reasons:
                issues += (NOISE_PREFIX + reasons[block.info.block_id],)
            if issues != block.info.issues:
                block = replace(block, info=replace(block.info, issues=issues))
        blocks.append(block)
    return replace(document, blocks=tuple(blocks))


def figure_policy_audit(document: ParsedDocument) -> dict:
    return {"policy_version": POLICY_VERSION, "decisions": [asdict(d) for d in figure_decisions(document)]}
