"""保守的同页图文关联；显式引用优先，歧义候选不自动挂接。"""

from __future__ import annotations

from dataclasses import replace
import re

from .contracts import (
    DocumentBlock, FigureBlock, FigureContextLink, ParsedDocument, RelatedContext, SourceRegion, TableBlock, TextBlock,
)
from .noise import suppression_reason


_SOURCE = re.compile(r"^\s*(?:(?:数据|资料|信息|图片|图表)\s*)?来源\s*[:：]")
_UNIT = re.compile(r"左轴|右轴|同比|(?i:\byoy\b)|单位\s*[:：]|[（(][^）)]{1,20}[）)]")
_CAPTION = re.compile(r"图(?:表)?\s*(?:\d+\s*[:：.]|[:：])|Figure\s*\d+\s*[:.]", re.I)


def caption_parts(text: str) -> tuple[str, ...]:
    matches = list(_CAPTION.finditer(text))
    if not matches or text[:matches[0].start()].strip():
        return ()
    return tuple(text[m.start():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
                 for i,m in enumerate(matches))


def context_text_allowed(owner: DocumentBlock, text: TextBlock) -> bool:
    """仅为明确的来源说明允许页脚进入图块上下文，不恢复其独立索引。"""
    if text.info.quality_state != "usable" or text.info.role == "toc" or suppression_reason(text):
        return False
    if isinstance(owner, FigureBlock) and len(caption_parts(text.text)) > 1:
        return False
    if text.info.role != "furniture":
        return True
    return isinstance(owner, FigureBlock) and bool(_SOURCE.match(text.text)) and any(
        link.text_id == text.info.block_id and link.relation == "source" for link in owner.context_links
    )


def figure_context_text(figure: FigureBlock, by_id: dict[str, DocumentBlock]) -> str:
    """保留原文与ID，向模型和检索明确标出版面推导关系。"""
    links = {link.text_id: link for link in figure.context_links}
    parts = []
    for identifier in dict.fromkeys((*figure.context.title_ids, *figure.context.text_ids)):
        text = by_id[identifier]
        if not context_text_allowed(figure, text):
            continue
        link = links.get(identifier)
        label = {"title": "图题", "legend_unit": "图例/单位", "source": "来源", "note": "图注"}.get(
            link.relation if link else ("title" if identifier in figure.context.title_ids else "note"), "关联文本",
        )
        if identifier in figure.context.layout_ids and text.info.role == "heading" and identifier in figure.context.text_ids:
            label = "同页章节"
        method = "版面关联，待核验" if (link and link.method == "layout") or identifier in figure.context.layout_ids else "原生引用"
        pages = ",".join(str(r.page) for r in text.info.regions)
        parts.append(f"[{label} p{pages} {method}] {text.text}")
    return "\n".join(parts)


def _region(block: DocumentBlock) -> SourceRegion | None:
    if len(block.info.regions) != 1 or block.info.regions[0].bbox is None:
        return None
    return block.info.regions[0]


def _area(box: tuple[float, float, float, float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def repair_figure_context(document: ParsedDocument) -> ParsedDocument:
    """纠正来源的关系类型，并释放错挂在边缘小标识上的异位图题。"""
    document.validate()
    by_id = {b.info.block_id: b for b in document.blocks}
    blocks = []
    for block in document.blocks:
        if not isinstance(block, FigureBlock):
            blocks.append(block)
            continue
        links = {link.text_id: link for link in block.context_links}
        for identifier in (*block.context.title_ids, *block.context.text_ids):
            links.setdefault(identifier, FigureContextLink(
                identifier, "title" if identifier in block.context.title_ids else "note",
                "layout" if identifier in block.context.layout_ids else "native",
            ))
        released, reclassified = [], []
        region = _region(block)
        for identifier, link in tuple(links.items()):
            text = by_id[identifier]
            if _SOURCE.match(text.text):
                if link.relation != "source":
                    reclassified.append(identifier)
                    links[identifier] = replace(link, relation="source")
                continue
            tr = _region(text)
            if (link.relation == "title" and caption_parts(text.text) and region and tr
                    and region.page == tr.page and _area(region.bbox) <= .025
                    and (region.bbox[3] <= .12 or region.bbox[1] >= .88)
                    and tr.bbox[1] >= region.bbox[3] and tr.bbox[1] - region.bbox[3] <= .04):
                targets = [other for other in document.blocks if isinstance(other, FigureBlock)
                           and other.info.block_id != block.info.block_id and _region(other)
                           and other.info.quality_state != "excluded" and other.info.role not in {"furniture", "toc"}
                           and not suppression_reason(other)
                           and _region(other).page == tr.page and _area(_region(other).bbox) >= .02
                           and 0 <= _region(other).bbox[1] - tr.bbox[3] <= .12
                           and max(tr.bbox[0], _region(other).bbox[0]) < min(tr.bbox[2], _region(other).bbox[2])]
                if len(targets) != 1:
                    continue
                # 只释放狭小页边标识的下方图题；普通图块的原生引用仍优先。
                released.append(identifier)
                del links[identifier]
        if released or reclassified:
            issues = tuple(dict.fromkeys((*block.info.issues,
                *("figure_context:caption_released:" + i for i in released),
                *("figure_context:source_reclassified:" + i for i in reclassified))))
            block = replace(block, info=replace(block.info, issues=issues), context_view=None)
        context = RelatedContext(
            tuple(i for i, link in links.items() if link.relation != "title"),
            tuple(i for i, link in links.items() if link.relation == "title"),
            tuple(i for i in block.context.layout_ids if i in links),
        )
        blocks.append(replace(block, context=context, context_links=tuple(links.values())))
    result = replace(document, blocks=tuple(blocks))
    result.validate()
    return result


def associate_chart_context(document: ParsedDocument) -> ParsedDocument:
    """为表格补充唯一的同页短题注，并为图表保留同页章节原文。"""
    document.validate()
    owners = [b for b in document.blocks if isinstance(b, (TableBlock, FigureBlock))
              and _region(b) and b.info.role not in {"toc", "furniture"}
              and b.info.quality_state != "excluded" and not suppression_reason(b)]
    owner_ids = {b.info.block_id for b in owners}
    texts = [b for b in document.blocks if isinstance(b, TextBlock) and _region(b)
             and b.info.quality_state == "usable" and b.info.role not in {"toc", "furniture"}
             and not suppression_reason(b)
             and 0 < len(b.text.strip()) <= 160]
    claimed = {i for b in owners for i in b.context.title_ids}
    titles: dict[str, list[str]] = {}
    for text in texts:
        if text.info.block_id in claimed or len(caption_parts(text.text)) > 1:
            continue
        if text.info.role not in {"heading", "caption"} and not re.match(
            r"\s*(?:图(?:表)?|表|Table|Figure)\s*(?:\d+\s*)?[:：.]", text.text, re.I,
        ):
            continue
        tr = _region(text)
        x0, y0, x1, y1 = tr.bbox
        if y1 - y0 > .06:
            continue
        candidates = []
        for owner in owners:
            region = _region(owner)
            if region.page != tr.page:
                continue
            ox0, oy0, ox1, _ = region.bbox
            overlap = max(0., min(x1, ox1) - max(x0, ox0)) / (x1 - x0)
            if (0 <= oy0 - y1 <= .08 and overlap >= .70
                    and ox0 <= (x0 + x1) / 2 <= ox1 and x1 - x0 <= 1.2 * (ox1 - ox0)):
                candidates.append((oy0 - y1, owner))
        candidates.sort(key=lambda item: item[0])
        if (not candidates or len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .015):
            continue
        owner = candidates[0][1]
        if isinstance(owner, TableBlock) and not owner.context.title_ids:
            titles.setdefault(owner.info.block_id, []).append(text.info.block_id)
    # 一个短题注只归属于唯一图表；共享的章节只提供主题，不作为精确回读标题。
    caption_ids = claimed | {i for ids in titles.values() for i in ids}
    blocks = []
    for block in document.blocks:
        if block.info.block_id not in owner_ids:
            blocks.append(block)
            continue
        added_titles = titles.get(block.info.block_id, [])
        if len(added_titles) != 1:
            added_titles = []
        region = _region(block)
        headings = [t for t in texts if t.info.role == "heading"
                    and t.info.block_id not in caption_ids and len(t.text) <= 120
                    and _region(t).page == region.page and _region(t).bbox[1] <= .25
                    and _region(t).bbox[3] <= region.bbox[1]
                    and _region(t).bbox[2] - _region(t).bbox[0] >= .25
                    and not re.match(r"\s*(?:图|表)\s*(?:\d+\s*)?[:：.]", t.text)]
        headings.sort(key=lambda t: _region(t).bbox[3], reverse=True)
        section_ids = []
        if headings and not (len(headings) > 1
                             and abs(_region(headings[0]).bbox[3] - _region(headings[1]).bbox[3]) < .015):
            section_ids = [headings[0].info.block_id]
        previous = block.context
        existing = set((*previous.title_ids, *previous.text_ids))
        inferred = tuple(i for i in (*added_titles, *section_ids) if i not in existing)
        context = RelatedContext(
            tuple(dict.fromkeys((*previous.text_ids, *section_ids))),
            tuple(dict.fromkeys((*previous.title_ids, *added_titles))),
            tuple(dict.fromkeys((*previous.layout_ids, *inferred))),
        )
        info = block.info
        if context.layout_ids:
            reason = "table_context_layout" if isinstance(block, TableBlock) else "figure_context_layout"
            info = replace(
                info, issues=tuple(dict.fromkeys((*info.issues, reason))), quality_state="uncertain",
                quality_reasons=tuple(dict.fromkeys((*info.quality_reasons, reason))),
            )
        blocks.append(replace(block, info=info, context=context))
    result = replace(document, blocks=tuple(blocks))
    result.validate()
    return result


def associate_figure_context(document: ParsedDocument) -> ParsedDocument:
    """仅补充短标题、带图例单位信号的文字及明确来源，不改写原始文字。"""
    document.validate()
    document = repair_figure_context(document)
    figures = [b for b in document.blocks if isinstance(b, FigureBlock) and _region(b)
               and b.info.role not in {"toc", "furniture"} and b.info.quality_state != "excluded"
               and not suppression_reason(b)
               and _area(_region(b).bbox) >= 0.02]
    assignments: dict[str, list[FigureContextLink]] = {b.info.block_id: [] for b in figures}
    by_id = {b.info.block_id: b for b in document.blocks}
    native_claims = set()
    for figure in figures:
        inferred = {link.text_id for link in figure.context_links if link.method == "layout"} | set(figure.context.layout_ids)
        native_claims.update(set((*figure.context.title_ids, *figure.context.text_ids)) - inferred)
    texts = [b for b in document.blocks if isinstance(b, TextBlock) and _region(b)
             and b.info.quality_state == "usable" and b.info.role != "toc"
             and not suppression_reason(b) and 0 < len(b.text.strip()) <= 160]
    figures_by_page: dict[int, list[FigureBlock]] = {}
    footer_sources_by_page: dict[int, list[TextBlock]] = {}
    for figure in figures:
        figures_by_page.setdefault(_region(figure).page, []).append(figure)
    for text in texts:
        region = _region(text)
        if _SOURCE.match(text.text) and region.bbox[1] >= 0.90:
            footer_sources_by_page.setdefault(region.page, []).append(text)
    for text in texts:
        if text.info.block_id in native_claims:
            continue
        parts = caption_parts(text.text)
        if len(parts) > 1:
            continue
        tr = _region(text)
        x0, y0, x1, y1 = tr.bbox
        if y1 - y0 > 0.05:
            continue
        page_figures = figures_by_page.get(tr.page, [])
        is_source = bool(_SOURCE.match(text.text))
        # 位于整页图表下方的唯一来源声明，可被各子图共享；不参与大范围裁剪。
        footer_sources = footer_sources_by_page.get(tr.page, [])
        if (is_source and y0 >= 0.90 and len(footer_sources) == 1 and page_figures
                and all(_region(f).bbox[3] <= y0 for f in page_figures)):
            for figure in page_figures:
                assignments[figure.info.block_id].append(FigureContextLink(text.info.block_id, "source", "layout"))
            continue
        if text.info.role == "furniture":
            continue
        candidates = []
        for figure in page_figures:
            fx0, fy0, fx1, fy1 = _region(figure).bbox
            overlap = max(0., min(x1, fx1) - max(x0, fx0)) / (x1 - x0)
            if overlap < (.60 if parts else .70) or not fx0 <= (x0 + x1) / 2 <= fx1 or x1 - x0 > 1.2 * (fx1 - fx0):
                continue
            relation, gap = None, None
            internal_title = (text.info.role in {"heading", "caption"} and overlap >= .95
                              and fy0 <= y0 < y1 <= fy0 + min(.06, .25 * (fy1-fy0)))
            if (not is_source and (text.info.role in {"heading", "caption"} or len(parts) == 1)
                    and (0 <= fy0 - y1 <= (.12 if parts else .04) or internal_title)):
                inferred = {link.text_id for link in figure.context_links if link.method == "layout"} | set(figure.context.layout_ids)
                if (set(figure.context.title_ids) - inferred
                        or internal_title and any(link.relation == "title" for link in assignments[figure.info.block_id])):
                    continue
                relation, gap = "title", max(0., fy0 - y1)
            elif is_source and 0 <= y0 - fy1 <= 0.04:
                relation, gap = "source", y0 - fy1
            elif _UNIT.search(text.text) and 0 <= y0 - fy1 <= 0.04:
                relation, gap = "legend_unit", y0 - fy1
            if relation:
                candidates.append((gap, figure.info.block_id, relation))
        candidates.sort()
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.015):
            continue
        _, owner, relation = candidates[0]
        assignments[owner].append(FigureContextLink(text.info.block_id, relation, "layout"))
    blocks = []
    for block in document.blocks:
        if block.info.block_id not in assignments:
            blocks.append(block)
            continue
        # 保留已有显式关系，补充依据；重复运行不会改变原有关系来源。
        links = {link.text_id: link for link in block.context_links}
        for identifier in block.context.title_ids:
            links.setdefault(identifier, FigureContextLink(identifier, "title", "layout" if identifier in block.context.layout_ids else "native"))
        for identifier in block.context.text_ids:
            relation = "source" if _SOURCE.match(by_id[identifier].text) else "note"
            links.setdefault(identifier, FigureContextLink(identifier, relation, "layout" if identifier in block.context.layout_ids else "native"))
        for link in assignments[block.info.block_id]:
            links.setdefault(link.text_id, link)
        context = RelatedContext(
            tuple(i for i, link in links.items() if link.relation != "title"),
            tuple(i for i, link in links.items() if link.relation == "title"),
            block.context.layout_ids,
        )
        blocks.append(replace(block, context=context, context_links=tuple(links.values())))
    result = replace(document, blocks=tuple(blocks))
    result.validate()
    return result


def context_view_region(
    document: ParsedDocument, figure: FigureBlock,
) -> tuple[SourceRegion, tuple[str, ...], tuple[str, ...]] | None:
    """扩展到邻近关联文字和少量边缘，遇其他图表阻挡时不强行扩图。"""
    origin = _region(figure)
    if origin is None or not figure.context_links:
        return None
    boxes, identifiers = [origin.bbox], []
    by_id = {b.info.block_id: b for b in document.blocks}
    for identifier in (*figure.context.title_ids, *figure.context.text_ids):
        text = by_id[identifier]
        region = _region(text)
        if region is None or region.page != origin.page or not context_text_allowed(figure, text):
            continue
        box, base = region.bbox, origin.bbox
        distance_y = max(0., base[1] - box[3], box[1] - base[3])
        distance_x = max(0., base[0] - box[2], box[0] - base[2])
        max_distance = .12 if identifier in figure.context.title_ids and caption_parts(text.text) else .055
        if distance_y <= max_distance and distance_x <= 0.04:
            boxes.append(box)
            identifiers.append(identifier)
    if not identifiers:
        return None
    base = origin.bbox
    box = [max(0., min(b[0] for b in boxes) - 0.02), max(0., min(b[1] for b in boxes) - 0.004),
           min(1., max(b[2] for b in boxes) + 0.02), min(1., max(b[3] for b in boxes) + 0.004)]
    barriers = [b for b in document.blocks if isinstance(b, (FigureBlock, TableBlock))
                and b.info.block_id != figure.info.block_id and _region(b) and _region(b).page == origin.page]
    # 两个同排、宽幅子图分别有自己的短标题时，以标题中心的中线划定阅读边界。
    # 仅用于阅读视图，保留原始裁图；不将邻图标题挂入本图语义上下文。
    title_ids = [i for i in figure.context.title_ids if _region(by_id[i]) and _region(by_id[i]).page == origin.page]
    peers = []
    if len(title_ids) == 1 and base[2] - base[0] >= .30:
        title = _region(by_id[title_ids[0]]).bbox
        for other in barriers:
            if not isinstance(other, FigureBlock) or len(other.context.title_ids) != 1:
                continue
            peer_id = other.context.title_ids[0]
            peer_title, peer_region = _region(by_id[peer_id]), _region(other)
            if peer_title is None or peer_title.page != origin.page:
                continue
            pt, ob = peer_title.bbox, peer_region.bbox
            center, peer_center = (title[0] + title[2]) / 2, (pt[0] + pt[2]) / 2
            if (ob[2] - ob[0] >= .30 and abs(center - peer_center) >= .30
                    and abs(center-(base[0]+base[2])/2) <= .20*(base[2]-base[0])
                    and abs(peer_center-(ob[0]+ob[2])/2) <= .20*(ob[2]-ob[0])
                    and abs((title[1] + title[3]) / 2 - (pt[1] + pt[3]) / 2) <= .025
                    and min(base[3], ob[3]) - max(base[1], ob[1]) >= .6 * min(base[3] - base[1], ob[3] - ob[1])):
                peers.append((other, (center + peer_center) / 2, peer_id, center < peer_center))
    boundary_ids = ()
    paired_id = None
    if len(peers) == 1:
        peer, split, peer_title_id, is_left = peers[0]
        peer_box = _region(peer).bbox
        # 短图题的中心不一定是绘图区中心。原始图块分离时，阅读边界必须留在空隙内，
        # 不能因为两个图题长度不同而切掉完整图块的右轴/左轴。
        left, right = (base, peer_box) if is_left else (peer_box, base)
        if left[2] < right[0] and not left[2] < split < right[0]:
            split = (left[2] + right[0]) / 2
        paired_id = peer.info.block_id
        boundary_ids = (title_ids[0], peer_title_id)
        if is_left:
            box[2] = min(split - .003, max(box[2], base[2] + .04))
        else:
            box[0] = max(split + .003, box[0])
    for other in barriers:
        if other.info.block_id == paired_id:
            continue
        ob = _region(other).bbox
        if min(base[3], ob[3]) > max(base[1], ob[1]):
            if (ob[0] + ob[2]) / 2 > (base[0] + base[2]) / 2:
                box[2] = min(box[2], max(base[2], ob[0] - 0.003))
                if max(b[2] for b in boxes) == base[2]:
                    box[2] = min(box[2], base[2])
            else:
                box[0] = max(box[0], min(base[0], ob[2] + 0.003))
                if min(b[0] for b in boxes) == base[0]:
                    box[0] = max(box[0], base[0])
        if min(base[2], ob[2]) > max(base[0], ob[0]):
            if ob[1] >= base[3]:
                box[3] = min(box[3], ob[1] - 0.003)
            elif ob[3] <= base[1]:
                box[1] = max(box[1], ob[3] + 0.003)
    def intersection(a, b):
        return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    if any(intersection(box, _region(other).bbox) - intersection(base, _region(other).bbox) > 0.002
           for other in barriers if other.info.block_id != paired_id):
        return None
    # 裁图不能声称包含已被边界截掉的关联文字。
    included = tuple(i for i in identifiers if (
        box[0] <= _region(by_id[i]).bbox[0] and box[1] <= _region(by_id[i]).bbox[1]
        and box[2] >= _region(by_id[i]).bbox[2] and box[3] >= _region(by_id[i]).bbox[3]
    ))
    if (not included or intersection(box, base) < .85 * _area(base)
            or (not boundary_ids and not (box[0] <= base[0] < base[2] <= box[2]
                                         and box[1] <= base[1] < base[3] <= box[3]))):
        return None
    return SourceRegion(origin.page, tuple(box)), included, boundary_ids
