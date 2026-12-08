"""结构化接口的真实PDF、原生JSON、资产与分段协议验证，模型服务使用Fake。"""

from copy import deepcopy
import json

import httpx
import pytest

from knowledge.ingestion.contracts import ParseRequest
from knowledge.ingestion.document_processing import (
    DocumentProcessor,
    DocumentValidationError,
    FigureBlock,
    JsonDocumentStore,
    TableBlock,
    TextBlock,
    to_parse_result,
)
from knowledge.ingestion.infrastructure.parsing.docling_document import (
    adapt_docling_document,
)
from knowledge.ingestion.infrastructure.parsing.docling_pdf import DoclingServiceAdapter
from knowledge.ingestion.infrastructure.parsing.local_document import _table_cells
from knowledge.ingestion.infrastructure.parsing.local_pdf import LocalPdfParserAdapter


@pytest.fixture
def pdf_path(tmp_path):
    import fitz

    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((50, 25), "S")
        page.insert_text((60, 100), "Financial data")
        for x in (60, 200, 340):
            page.draw_line((x, 180), (x, 280))
        for y in (180, 230, 280):
            page.draw_line((60, y), (340, y))
        for point, text in [
            ((70, 210), "Metric"),
            ((210, 210), "Value"),
            ((70, 260), "Revenue"),
            ((210, 260), "100"),
        ]:
            page.insert_text(point, text)
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), False)
        pix.set_rect(pix.irect, (255, 0, 0))
        page.insert_image(fitz.Rect(60, 400, 160, 500), stream=pix.tobytes("png"))
        pdf.new_page(width=600, height=800).insert_text((60, 100), "Second page")
        pdf.save(path)
    return path


def native_payload():
    def prov(box):
        return [
            {
                "page_no": 1,
                "bbox": {
                    **dict(zip(("l", "t", "r", "b"), box)),
                    "coord_origin": "TOPLEFT",
                },
            }
        ]

    cells = [
        {
            "start_row_offset_idx": r,
            "end_row_offset_idx": r + 1,
            "start_col_offset_idx": c,
            "end_col_offset_idx": c + 1,
            "text": text,
            "column_header": r == 0,
            "row_header": c == 0,
        }
        for r, row in enumerate((("Metric", "Value"), ("Revenue", "100")))
        for c, text in enumerate(row)
    ]
    return {
        "document": {
            "json_content": {
                "schema_name": "DoclingDocument",
                "pages": {"1": {"size": {"width": 600, "height": 800}}},
                "body": {
                    "self_ref": "#/body",
                    "parent": None,
                    "children": [
                        {"$ref": "#/texts/0"},
                        {"$ref": "#/pictures/0"},
                        {"$ref": "#/texts/1"},
                    ],
                },
                "furniture": {"self_ref": "#/furniture", "children": []},
                "groups": [],
                "texts": [
                    {
                        "self_ref": "#/texts/0",
                        "label": "section_header",
                        "text": "Financial data",
                        "parent": {"$ref": "#/body"},
                        "children": [{"$ref": "#/tables/0"}],
                        "prov": prov((60, 85, 200, 105)),
                    },
                    {
                        "self_ref": "#/texts/1",
                        "label": "footnote",
                        "text": "Unit: CNY",
                        "parent": {"$ref": "#/body"},
                        "prov": prov((60, 300, 200, 320)),
                    },
                    {
                        "self_ref": "#/texts/2",
                        "label": "text",
                        "text": "2025",
                        "parent": {"$ref": "#/pictures/0"},
                        "prov": prov((70, 420, 120, 440)),
                    },
                ],
                "tables": [
                    {
                        "self_ref": "#/tables/0",
                        "label": "table",
                        "parent": {"$ref": "#/texts/0"},
                        "captions": [{"$ref": "#/texts/0"}],
                        "footnotes": [{"$ref": "#/texts/1"}],
                        "children": [],
                        "prov": prov((60, 180, 340, 280)),
                        "data": {"num_rows": 2, "num_cols": 2, "table_cells": cells},
                    }
                ],
                "pictures": [
                    {
                        "self_ref": "#/pictures/0",
                        "label": "picture",
                        "parent": {"$ref": "#/body"},
                        "children": [{"$ref": "#/texts/2"}],
                        "captions": [{"$ref": "#/texts/0"}],
                        "prov": prov((60, 400, 160, 500)),
                    }
                ],
            }
        },
        "status": "success",
    }


@pytest.mark.asyncio
async def test_local_preserves_cells_and_short_text_without_tokenizer_or_markdown(
    pdf_path, tmp_path, monkeypatch
):
    from knowledge.ingestion.infrastructure.parsing import tokenization

    def forbidden(*args, **kwargs):
        raise AssertionError("结构化入口不能加载Tokenizer或生成Markdown")

    monkeypatch.setattr(tokenization, "_load_tokenizer", forbidden)
    store = JsonDocumentStore(tmp_path / "assets")
    doc = await LocalPdfParserAdapter().parse_document(
        ParseRequest(str(pdf_path)), store=store
    )
    table = next(b for b in doc.blocks if isinstance(b, TableBlock))
    assert (table.row_count, table.column_count) == (2, 2)
    assert [c.text for c in table.cells] == ["Metric", "Value", "Revenue", "100"]
    assert all(c.column_header is None for c in table.cells)
    assert any(isinstance(b, TextBlock) and b.text == "S" for b in doc.blocks)
    assert not any(isinstance(b, TextBlock) and b.text == "Revenue" for b in doc.blocks)
    assert store.resolve_source_pdf(doc.source_pdf).read_bytes() == pdf_path.read_bytes()
    assert store.load(doc.document_id) == doc


@pytest.mark.asyncio
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
async def test_local_crop_matches_rotated_visible_page(pdf_path, tmp_path, rotation):
    import fitz

    target = tmp_path / f"rotation_{rotation}.pdf"
    with fitz.open(pdf_path) as pdf:
        pdf[0].set_rotation(rotation)
        pdf.save(target)
    store = JsonDocumentStore(tmp_path / "assets")
    doc = await LocalPdfParserAdapter().parse_document(
        ParseRequest(str(target)), store=store
    )
    image = next(b for b in doc.blocks if isinstance(b, FigureBlock))
    pixmap = fitz.Pixmap(store.load_asset(image.asset))
    red, green, blue = pixmap.pixel(pixmap.width // 2, pixmap.height // 2)
    assert red > 220 and green < 30 and blue < 30
    assert image.info.regions[0].page == 1


@pytest.mark.asyncio
async def test_mismatched_cropbox_keeps_cells_with_unknown_table_bbox(
    pdf_path, tmp_path
):
    import fitz

    target = tmp_path / "cropped.pdf"
    with fitz.open(pdf_path) as pdf:
        pdf[0].set_cropbox(fitz.Rect(20, 40, 580, 760))
        pdf.save(target)
    doc = await LocalPdfParserAdapter().parse_document(
        ParseRequest(str(target)), store=JsonDocumentStore(tmp_path / "assets")
    )
    table = next(b for b in doc.blocks if isinstance(b, TableBlock))
    assert "coordinate_system_mismatch" in table.info.issues
    assert table.info.regions[0].bbox is None
    assert any(c.text == "100" for c in table.cells)


def test_local_ragged_matrix_keeps_final_column_and_merged_span():
    cells, rows, cols = _table_cells(
        [["Merged"], ["A", "7"]],
        [[(0, 0, 100, 10), None], [(0, 10, 50, 20), (50, 10, 100, 20)]],
        1,
        100,
        20,
        True,
    )
    assert (rows, cols) == (2, 2)
    assert cells[0].column_end == 2
    assert cells[-1].text == "7" and cells[-1].column_start == 1


def test_docling_native_preserves_cells_context_and_owned_ocr(pdf_path, tmp_path):
    payload = native_payload()
    before = deepcopy(payload)
    store = JsonDocumentStore(tmp_path / "assets")
    doc = adapt_docling_document(ParseRequest(str(pdf_path)), payload, store=store)
    table = next(b for b in doc.blocks if isinstance(b, TableBlock))
    image = next(b for b in doc.blocks if isinstance(b, FigureBlock))
    assert [c.text for c in table.cells] == ["Metric", "Value", "Revenue", "100"]
    assert len(table.context.title_ids) == 1 and len(table.context.text_ids) == 1
    assert [s.text for s in image.ocr_spans] == ["2025"]
    assert not any(isinstance(b, TextBlock) and b.text == "2025" for b in doc.blocks)
    assert table.asset and image.asset
    assert payload == before == json.loads(store.load_asset(doc.raw_parse_asset))


def test_docling_does_not_reverse_parse_serialized_chunks(pdf_path, tmp_path):
    with pytest.raises(DocumentValidationError, match="原生文档JSON"):
        adapt_docling_document(
            ParseRequest(str(pdf_path)),
            {"chunks": [{"text": "| A |"}]},
            store=JsonDocumentStore(tmp_path / "assets"),
        )


def test_docling_failed_conversion_has_clear_error_and_preserves_response(
    pdf_path, tmp_path
):
    store = JsonDocumentStore(tmp_path / "assets")
    payload = {"document": None, "status": "failure"}
    with pytest.raises(DocumentValidationError, match="原生文档JSON"):
        adapt_docling_document(ParseRequest(str(pdf_path)), payload, store=store)
    saved = list((store.root / "assets").glob("*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text(encoding="utf-8")) == payload


def test_docling_invalid_spans_are_flagged_and_original_response_retained(
    pdf_path, tmp_path
):
    payload = native_payload()
    cells = payload["document"]["json_content"]["tables"][0]["data"]["table_cells"]
    cells.append(deepcopy(cells[0]))
    store = JsonDocumentStore(tmp_path / "assets")
    doc = adapt_docling_document(ParseRequest(str(pdf_path)), payload, store=store)
    table = next(b for b in doc.blocks if isinstance(b, TableBlock))
    assert table.cells == ()
    assert "invalid_table_structure_preserved_in_native_json" in table.info.issues
    assert (
        len(
            json.loads(store.load_asset(doc.raw_parse_asset))["document"][
                "json_content"
            ]["tables"][0]["data"]["table_cells"]
        )
        == 5
    )


def test_docling_directory_role_and_bottom_left_origin(pdf_path, tmp_path):
    payload = native_payload()
    table = payload["document"]["json_content"]["tables"][0]
    table["label"] = "document_index"
    table["prov"][0]["bbox"] = {
        "l": 60,
        "r": 340,
        "t": 620,
        "b": 520,
        "coord_origin": "BOTTOMLEFT",
    }
    doc = adapt_docling_document(
        ParseRequest(str(pdf_path)),
        payload,
        store=JsonDocumentStore(tmp_path / "assets"),
    )
    block = next(b for b in doc.blocks if isinstance(b, TableBlock))
    assert block.info.role == "toc"
    assert block.info.regions[0].bbox == (0.1, 0.225, 340 / 600, 0.35)


@pytest.mark.parametrize("rotation", [90, 270])
def test_docling_unrotated_coordinates_map_to_rotated_pdf(pdf_path, tmp_path, rotation):
    import fitz

    path = tmp_path / f"native_rotation_{rotation}.pdf"
    with fitz.open(pdf_path) as pdf:
        pdf[0].set_rotation(rotation)
        pdf.save(path)
    store = JsonDocumentStore(tmp_path / "assets")
    doc = adapt_docling_document(ParseRequest(str(path)), native_payload(), store=store)
    image = next(b for b in doc.blocks if isinstance(b, FigureBlock))
    pix = fitz.Pixmap(store.load_asset(image.asset))
    red, green, blue = pix.pixel(pix.width // 2, pix.height // 2)
    assert red > 220 and green < 30 and blue < 30


def test_partial_warning_survives_storage_and_bridge(pdf_path, tmp_path):
    payload = native_payload()
    payload.update(status="partial_success", errors=[{"error_message": "fixture"}])
    store = JsonDocumentStore(tmp_path / "assets")
    doc = adapt_docling_document(ParseRequest(str(pdf_path)), payload, store=store)
    store.save(doc)
    assert store.load(doc.document_id).warnings == doc.warnings
    assert (
        "docling_conversion_status:partial_success"
        in to_parse_result(DocumentProcessor(count_tokens=len).process(doc)).warnings
    )


@pytest.mark.asyncio
async def test_local_extract_failure_preserves_text_and_warning(
    pdf_path, tmp_path, monkeypatch
):
    import pdfplumber.table

    def fail(*args, **kwargs):
        raise ValueError("fixture extraction failure")

    monkeypatch.setattr(pdfplumber.table.Table, "extract", fail)
    doc = await LocalPdfParserAdapter().parse_document(
        ParseRequest(str(pdf_path)), store=JsonDocumentStore(tmp_path / "assets")
    )
    assert any("table_extraction_failed" in w for w in doc.warnings)
    assert any(isinstance(b, TextBlock) and b.text == "100" for b in doc.blocks)
    assert next(b for b in doc.blocks if isinstance(b, TableBlock)).cells == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_docling_native_protocol_segments_retry_and_asset_lifetime(
    pdf_path, tmp_path, monkeypatch, retry
):
    posts = 0
    uploads = []
    paths = []
    original_split = DoclingServiceAdapter._split_pdf

    def split(path, directory, size):
        result = original_split(path, directory, size)
        paths.extend(s.path for s in result)
        return result

    monkeypatch.setattr(DoclingServiceAdapter, "_split_pdf", staticmethod(split))

    def handler(request):
        nonlocal posts
        if request.method == "POST":
            posts += 1
            assert request.url.path == "/v1/convert/file/async"
            uploads.append(request.content.decode("latin-1"))
            if retry and posts == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"task_id": str(posts)})
        if request.url.path == "/ready":
            return httpx.Response(200)
        if "/status/" in request.url.path:
            return httpx.Response(200, json={"task_status": "success"})
        return httpx.Response(200, json=native_payload())

    store = JsonDocumentStore(tmp_path / "assets")
    adapter = DoclingServiceAdapter(
        base_url="http://docling.test",
        max_pages_per_task=1,
        transport=httpx.MockTransport(handler),
    )
    doc = await adapter.parse_document(
        ParseRequest(str(pdf_path), ocr_policy="disabled"), store=store
    )
    tables = [b for b in doc.blocks if isinstance(b, TableBlock)]
    assert len(tables) == 2 and [b.info.regions[0].page for b in tables] == [1, 2]
    assert tables[0].info.block_id != tables[1].info.block_id
    assert posts == 2 + int(retry)
    assert all(
        'name="to_formats"' in u and "chunking_max_tokens" not in u for u in uploads
    )
    assert all(not p.exists() for p in paths)
    assert len(json.loads(store.load_asset(doc.raw_parse_asset))["segments"]) == 2
    assert store.load(doc.document_id) == doc
    assert store.resolve_source_pdf(doc.source_pdf).read_bytes() == pdf_path.read_bytes()
    result = DocumentProcessor(count_tokens=len, max_tokens=300).process(doc)
    assert to_parse_result(result).chunks
