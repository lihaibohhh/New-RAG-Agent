"""Local和Docling共用的轻量目录规则；确认导航后默认不参与事实索引。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import re
import unicodedata

from .contracts import ParsedDocument, TableBlock, TextBlock


@dataclass(frozen=True)
class NavigationLine:
    text: str
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class NavigationDecision:
    confirmed: bool
    reasons: tuple[str, ...] = ()
    entry_count: int = 0
    mixed_content: bool = False


_HEADINGS = {
    "目录", "目次", "contents", "tableofcontents", "目录contents",
    "图表目录", "图目录", "表目录", "目录(续)", "目录(续页)",
    "contents(continued)", "tableofcontents(continued)",
}
_NUMBERED = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){1,3}\s+"
    r"|(?:\d{1,2}(?:\.\d{1,2}){0,3}|[一二三四五六七八九十]+)\s*[、.)．]\s*"
    r"|第[一二三四五六七八九十0-9]+[章节篇部分]+\s*|[图表]\s*\d{1,3}\s*[.:、]?\s*)(.+)$"
)
_LEADER = re.compile(r"^(.+?)(?:\.{3,}|…{2,}|⋯{2,}|·{3,})\s*(?:\d{1,3}|[ivxlcdm]+)$", re.I)


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def classify_navigation(lines: Sequence[NavigationLine]) -> NavigationDecision:
    """只确认强证据；没有明确标题的续页不自动继承目录属性。"""
    unique = []
    seen = set()
    for line in lines:
        for text in line.text.splitlines():
            text = _normalized(text)
            key = re.sub(r"\s+", "", text).casefold()
            if key and key not in seen:
                unique.append(NavigationLine(text, line.bbox))
                seen.add(key)
    heading = any(
        re.sub(r"\s+", "", line.text).casefold().rstrip(":") in _HEADINGS
        and ((line.bbox is not None and line.bbox[1] <= .35)
             or (line.bbox is None and index < 12))
        for index, line in enumerate(unique)
    )
    if not heading:
        return NavigationDecision(False)
    entries = []
    for line in unique:
        match = _LEADER.match(line.text) or _NUMBERED.match(line.text)
        if not match:
            continue
        title = match.group(1).strip()
        if not 2 <= len(title) <= 80 or not any(c.isalpha() for c in title):
            continue
        # 编号行可以有年份或页码，密集财务数值行则不能单靠编号算目录项。
        if len(re.findall(r"\d[\d,.]*", title)) >= 3:
            continue
        entries.append(line.text)
    if len(entries) < 3:
        return NavigationDecision(False, ("navigation_heading_without_enough_entries",), len(entries))
    extra = [line.text for line in unique if line.text not in entries
             and re.sub(r"\s+", "", line.text).casefold().rstrip(":") not in _HEADINGS
             and not re.fullmatch(r"[\d\s.·…⋯\-—–]+", line.text)]
    mixed = sum(len(text) for text in extra) > 80
    return NavigationDecision(True, ("navigation_heading_and_entries",), len(entries), mixed)


def annotate_navigation(
    document: ParsedDocument,
    page_lines: Mapping[int, Sequence[NavigationLine]] | None = None,
) -> ParsedDocument:
    """以相同规则给两条解析路径标记导航页；不扩散原生块级toc标签。"""
    grouped = defaultdict(list)
    for page, lines in (page_lines or {}).items():
        grouped[page].extend(lines)
    source_text_pages = {page for page, lines in grouped.items() if any(line.text.strip() for line in lines)}
    for block in document.blocks:
        if block.info.role == "furniture":
            continue
        pages = {r.page for r in block.info.regions}
        if len(pages) != 1:
            continue
        page = next(iter(pages))
        # 可读原页文字的坐标优先，不能被整表bbox替代后把页底“目录”搬到页首。
        if page in source_text_pages:
            continue
        bbox = block.info.regions[0].bbox
        if isinstance(block, TextBlock):
            grouped[page].append(NavigationLine(block.text, bbox))
        elif isinstance(block, TableBlock):
            grouped[page].extend(NavigationLine(c.text, bbox) for c in block.cells)
    decisions = {p: classify_navigation(lines) for p, lines in grouped.items()}
    blocks = []
    changed = False
    for block in document.blocks:
        pages = {r.page for r in block.info.regions}
        if (block.info.role != "furniture" and pages
                and all(decisions.get(p, NavigationDecision(False)).confirmed for p in pages)):
            issues = list(block.info.issues)
            issues.append("navigation_heading_and_entries")
            if any(decisions[p].mixed_content for p in pages):
                issues.append("navigation_mixed_page_omitted")
            info = replace(block.info, role="toc", issues=tuple(dict.fromkeys(issues)))
            if info != block.info:
                block = replace(block, info=info)
                changed = True
        blocks.append(block)
    return replace(document, blocks=tuple(blocks)) if changed else document


def navigation_only(document: ParsedDocument) -> bool:
    """仅对已覆盖全部原页、且只有导航/家具的文档返回主动跳过。"""
    if not document.blocks or not any(b.info.role == "toc" for b in document.blocks):
        return False
    if any(b.info.role not in {"toc", "furniture"} for b in document.blocks):
        return False
    pages = {r.page for b in document.blocks for r in b.info.regions}
    return document.page_count is not None and pages == set(range(1, document.page_count + 1))


def navigation_pages(document: ParsedDocument) -> set[int]:
    roles = defaultdict(set)
    for block in document.blocks:
        if block.info.role != "furniture":
            for region in block.info.regions:
                roles[region.page].add(block.info.role)
    return {page for page, values in roles.items() if values == {"toc"}}
