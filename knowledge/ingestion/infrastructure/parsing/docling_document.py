"""将Docling原生文档映射为类型化块；不消费上游序列化Chunk。"""

from __future__ import annotations

from dataclasses import replace
import json

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    BlockInfo,
    DocumentValidationError,
    FigureBlock,
    JsonDocumentStore,
    OcrSpan,
    ParsedDocument,
    RelatedContext,
    SourcePdfRef,
    TableBlock,
    TableCell,
    TextBlock,
)
from knowledge.ingestion.parsing import source_identity
from knowledge.ingestion.document_processing.navigation import annotate_navigation, classify_navigation

from .document_support import (
    block_id, crop_preview, docling_region, document_id, navigation_lines_from_page,
)


_ROLES = {
    "text": "body",
    "paragraph": "body",
    "list_item": "body",
    "title": "heading",
    "section_header": "heading",
    "caption": "caption",
    "footnote": "note",
    "page_header": "furniture",
    "page_footer": "furniture",
    "document_index": "toc",
}


def native_document(payload: dict) -> dict:
    """支持转换结果和已保存的带converted_doc分块响应，拒绝仅有chunks的结果。"""
    payload = payload.get("result", payload)
    if not isinstance(payload, dict):
        raise DocumentValidationError("Docling原生结果必须为对象")
    if "document" in payload:
        wrapper = payload["document"]
        native = wrapper.get("json_content") if isinstance(wrapper, dict) else None
    elif "documents" in payload:
        if len(payload["documents"]) != 1:
            raise DocumentValidationError("每个上传页段必须返回唯一原生文档")
        item = payload["documents"][0]
        wrapper = item.get("content", item) if isinstance(item, dict) else None
        native = wrapper.get("json_content") if isinstance(wrapper, dict) else None
    else:
        native = payload
    if isinstance(native, str):
        native = json.loads(native)
    if not isinstance(native, dict) or not all(
        key in native for key in ("texts", "tables", "pictures")
    ):
        raise DocumentValidationError(
            "Docling结果缺少原生文档JSON，不能从Markdown反推单元格"
        )
    return native


def adapt_docling_document(
    request: ParseRequest,
    payload: dict,
    *,
    store: JsonDocumentStore,
    page_offset: int = 0,
    segment_id: str = "full",
    source_pdf: SourcePdfRef | None = None,
) -> ParsedDocument:
    """坐标映射回原PDF，保存源响应与裁剪；跨页关联仅沿显式引用。"""
    import fitz

    if source_pdf is None:
        source_pdf = store.reference_source_pdf(
            request.file_path, source_root=request.source_root,
        )
    raw_asset = store.save_asset(
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        media_type="application/json",
    )
    native = native_document(payload)
    repair_audit = payload.get("result", payload).get("repair_audit")
    repaired_tables = set()
    if repair_audit is not None:
        if (not isinstance(repair_audit, dict) or type(repair_audit.get("version")) is not int
                or repair_audit["version"] != 1):
            raise DocumentValidationError("Docling修复审计版本无效")
        records = repair_audit.get("tables")
        if not isinstance(records, list):
            raise DocumentValidationError("Docling修复审计缺少表格记录")
        known_tables = {table.get("self_ref", f"#/tables/{index}"): table
                        for index, table in enumerate(native["tables"])}
        for record in records:
            if not isinstance(record, dict):
                raise DocumentValidationError("Docling修复审计表格记录无效")
            reference = record.get("table_ref")
            if not isinstance(reference, str) or reference not in known_tables:
                raise DocumentValidationError("Docling修复审计指向未知表格")
            if not isinstance(record.get("changes"), list) or not record["changes"]:
                raise DocumentValidationError("Docling修复审计缺少变更依据")
            if (type(record.get("page")) is not int or record["page"] not in
                    {p.get("page_no") for p in known_tables[reference].get("prov", [])}):
                raise DocumentValidationError("Docling修复审计页码与表格不一致")
            repaired_tables.add(reference)
    source_file, industry = source_identity(request.file_path, request.source_root)
    identifier = document_id(request.file_path)
    nodes = {}
    collections = {}
    for collection in ("texts", "tables", "pictures", "groups"):
        for index, item in enumerate(native.get(collection, [])):
            reference = item.get("self_ref", f"#/{collection}/{index}")
            if reference in nodes:
                raise DocumentValidationError("Docling原生元素引用重复")
            nodes[reference] = item
            collections[reference] = collection
    for root in ("body", "furniture"):
        if isinstance(native.get(root), dict):
            nodes[f"#/{root}"] = native[root]

    def descendants(reference):
        found = []
        stack = [reference]
        seen = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in nodes:
                found.append(current)
                stack.extend(
                    reversed([r["$ref"] for r in nodes[current].get("children", [])])
                )
        return found

    body_order = descendants("#/body")
    furniture = set(descendants("#/furniture"))
    order = list(
        dict.fromkeys([*body_order, *descendants("#/furniture"), *collections])
    )
    explicit_order = {reference: index for index, reference in enumerate(body_order)}
    context_refs = {
        r["$ref"]
        for node in nodes.values()
        for key in ("captions", "footnotes")
        for r in node.get(key, [])
    }
    ocr_by_picture = {
        reference: [
            r
            for r in descendants(reference)[1:]
            if collections.get(r) == "texts"
            and r not in context_refs
            and _ROLES.get(nodes[r].get("label")) not in {"heading", "caption", "note"}
        ]
        for reference, collection in collections.items()
        if collection == "pictures"
    }
    owned_ocr = {r for references in ocr_by_picture.values() for r in references}
    retained_texts = {
        r
        for r, collection in collections.items()
        if collection == "texts" and r not in owned_ocr
    }
    issues_by_ref = {}

    with fitz.open(request.file_path) as pdf:
        source_pages = {
            p["page_no"] + page_offset for node in nodes.values() for p in node.get("prov", [])
            if isinstance(p.get("page_no"), int) and not isinstance(p["page_no"], bool)
            and 1 <= p["page_no"] + page_offset <= len(pdf)
        }
        page_lines = {page: navigation_lines_from_page(pdf[page - 1]) for page in source_pages}
        navigation_pages = {page for page, lines in page_lines.items() if classify_navigation(lines).confirmed}

        def regions(item):
            result = []
            for provenance in item.get("prov", []):
                local_page = provenance["page_no"]
                if (
                    isinstance(local_page, bool)
                    or not isinstance(local_page, int)
                    or local_page < 1
                ):
                    raise DocumentValidationError("Docling原页页码无效")
                page_no = local_page + page_offset
                if not 1 <= page_no <= len(pdf):
                    raise DocumentValidationError("Docling来源页超过原PDF")
                size = native.get("pages", {}).get(str(local_page), {}).get("size", {})
                page = pdf[page_no - 1]
                width, height = (
                    size.get("width", page.rect.width),
                    size.get("height", page.rect.height),
                )
                box = provenance.get("bbox")
                coords = (box["l"], box["t"], box["r"], box["b"]) if box else None
                result.append(
                    docling_region(
                        page,
                        page_no,
                        coords,
                        width,
                        height,
                        bottom_left=bool(
                            box and box.get("coord_origin") == "BOTTOMLEFT"
                        ),
                    )
                )
            return tuple(dict.fromkeys(result))

        def preview(reference, sources):
            if not sources:
                issues_by_ref[reference].append("missing_bbox")
                return None
            if len(sources) > 1:
                issues_by_ref[reference].append("multiple_regions_preview_first_only")
            try:
                return crop_preview(pdf[sources[0].page - 1], sources[0], store)
            except Exception:
                issues_by_ref[reference].append("preview_render_failed")
                return None

        blocks = []
        for reference in order:
            collection = collections.get(reference)
            if (
                collection not in {"texts", "tables", "pictures"}
                or reference in owned_ocr
            ):
                continue
            item = nodes[reference]
            sources = regions(item)
            issues = []
            issues_by_ref[reference] = issues
            if reference in repaired_tables:
                issues.append("table_alignment_repaired")
            if not sources or any(r.bbox is None for r in sources):
                issues.append("missing_bbox")
            role = (
                "furniture"
                if reference in furniture
                else _ROLES.get(item.get("label"), "unknown")
            )
            if role != "furniture" and sources and all(r.page in navigation_pages for r in sources):
                role = "toc"
            ancestor = (item.get("parent") or {}).get("$ref")
            ancestor_seen = set()
            while (
                role != "furniture"
                and ancestor in nodes
                and ancestor not in ancestor_seen
            ):
                ancestor_seen.add(ancestor)
                if nodes[ancestor].get("label") == "document_index":
                    role = "toc"
                ancestor = (nodes[ancestor].get("parent") or {}).get("$ref")
            if reference not in explicit_order:
                issues.append("reading_order_unavailable")
            info = BlockInfo(
                block_id(identifier, reference, segment_id),
                identifier,
                sources,
                role=role,
                native_ref=reference,
                segment_id=segment_id,
                reading_order=explicit_order.get(reference),
            )
            if collection == "texts":
                block = TextBlock(info, item.get("text", ""))
            else:
                asset = None if role == "toc" else preview(reference, sources)
                if collection == "pictures":
                    spans = []
                    for text_ref in ocr_by_picture[reference]:
                        origins = regions(nodes[text_ref])
                        origin = origins[0] if len(origins) == 1 else None
                        if (
                            origin is not None
                            and sources
                            and origin.page not in {r.page for r in sources}
                        ):
                            issues.append("ocr_provenance_mismatch")
                            origin = None
                        spans.append(OcrSpan(nodes[text_ref].get("text", ""), origin))
                    block = FigureBlock(info, asset, tuple(spans))
                else:
                    data = item.get("data", {})
                    cells = []
                    for cell in data.get("table_cells", []):
                        cell_regions = ()
                        if len(sources) == 1 and cell.get("bbox"):
                            cell_regions = regions(
                                {
                                    "prov": [
                                        {
                                            "page_no": sources[0].page - page_offset,
                                            "bbox": cell["bbox"],
                                        }
                                    ]
                                }
                            )
                        cells.append(
                            TableCell(
                                cell["start_row_offset_idx"],
                                cell["end_row_offset_idx"],
                                cell["start_col_offset_idx"],
                                cell["end_col_offset_idx"],
                                cell.get("text", ""),
                                cell.get("column_header"),
                                cell.get("row_header"),
                                cell_regions,
                            )
                        )
                    block = TableBlock(
                        info,
                        _positive(data.get("num_rows")),
                        _positive(data.get("num_cols")),
                        tuple(cells),
                        asset,
                    )
                    try:
                        ParsedDocument(
                            identifier,
                            source_file,
                            "docling",
                            (block,),
                            page_count=len(pdf),
                            source_pdf=source_pdf,
                        ).validate()
                    except DocumentValidationError:
                        issues.append(
                            "invalid_table_structure_preserved_in_native_json"
                        )
                        block = replace(block, cells=())
            blocks.append(block)

        # 图题/脚注和父标题只沿原生引用映射，绝不按距离猜测单位或续表。
        linked = []
        for block in blocks:
            reference = block.info.native_ref
            item = nodes[reference]
            issues = issues_by_ref[reference]
            if isinstance(block, (TableBlock, FigureBlock)):
                titles = []
                texts = []
                for key, target in (("captions", titles), ("footnotes", texts)):
                    for ref in item.get(key, []):
                        if ref["$ref"] in retained_texts:
                            target.append(block_id(identifier, ref["$ref"], segment_id))
                        else:
                            issues.append("unresolved_context_reference")
                parent = (item.get("parent") or {}).get("$ref")
                seen = set()
                while parent in nodes and parent not in seen:
                    seen.add(parent)
                    if (
                        parent in retained_texts
                        and _ROLES.get(nodes[parent].get("label")) == "heading"
                    ):
                        titles.append(block_id(identifier, parent, segment_id))
                    parent = (nodes[parent].get("parent") or {}).get("$ref")
                block = replace(
                    block,
                    context=RelatedContext(
                        tuple(dict.fromkeys(texts)), tuple(dict.fromkeys(titles))
                    ),
                )
            linked.append(
                replace(
                    block, info=replace(block.info, issues=tuple(dict.fromkeys(issues)))
                )
            )
        metadata = payload.get("result", payload)
        warnings = (
            ()
            if metadata.get("status") in (None, "success")
            else (f"docling_conversion_status:{metadata['status']}",)
        )
        if metadata.get("errors"):
            warnings += (f"docling_reported_errors:{len(metadata['errors'])}",)
        if repair_audit is not None and repair_audit.get("picture_fallback"):
            warnings += ("docling_picture_split_reverted: 图片拆分未确认，已从原PDF重做并保留原生图块",)
        document = ParsedDocument(
            identifier,
            source_file,
            "docling",
            tuple(linked),
            page_count=len(pdf),
            source_pdf=source_pdf,
            raw_parse_asset=raw_asset,
            industry=industry,
            warnings=warnings,
        )
        document = annotate_navigation(document, page_lines)
        document.validate()
        return document


def _positive(value):
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
        else None
    )
