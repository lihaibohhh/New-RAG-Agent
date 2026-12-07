"""原始证据保全、单元格结构与图表关联的离线契约验证。"""

from dataclasses import replace
import json

import pytest

from knowledge.ingestion.document_processing.contracts import (
    AssetRef,
    BlockInfo,
    ParsedDocument,
    DocumentValidationError,
    FigureBlock,
    OcrSpan,
    RelatedContext,
    SourceRegion,
    TableCell,
    TableBlock,
    TextBlock,
)


def info(identifier, *, role="unknown", page=40):
    return BlockInfo(identifier, "report", regions=(SourceRegion(page),), role=role)


def document(*blocks):
    return ParsedDocument(
        "report", "电力/测试报告.pdf", "test-parser", tuple(blocks), page_count=40
    )


def table():
    return TableBlock(
        info("table"),
        row_count=3,
        column_count=2,
        cells=(
            TableCell(0, 1, 0, 1, "发行人", column_header=True),
            TableCell(0, 1, 1, 2, "资产总计", column_header=True),
            TableCell(1, 2, 0, 1, "龙源电力"),
            TableCell(1, 2, 1, 2, "2,625.21"),
            TableCell(2, 3, 0, 1, "测试主体"),
            TableCell(2, 3, 1, 2, "—"),
        ),
    )


def test_related_text_and_title_remain_separate_from_image_payload():
    title = TextBlock(info("title", role="caption"), "图2 装机容量")
    text = TextBlock(info("paragraph", role="body"), "清洁电源装机容量有所增长。")
    note = TextBlock(info("note", role="note"), "单位：万千瓦")
    image = FigureBlock(
        info("figure"),
        asset=AssetRef("image", "assets/figure.png", "image/png"),
        context=RelatedContext(text_ids=("paragraph", "note"), title_ids=("title",)),
    )
    saved = json.loads(
        json.dumps(document(title, text, note, image).to_dict(), ensure_ascii=False)
    )
    payload = saved["blocks"][-1]
    assert payload["kind"] == "figure"
    assert payload["context"] == {
        "text_ids": ["paragraph", "note"],
        "title_ids": ["title"],
    }
    assert "text" not in payload
    assert len(saved["blocks"]) == 4
    assert payload["ocr_spans"] == []


def test_image_without_text_is_not_dropped():
    image = FigureBlock(
        info("figure"), asset=AssetRef("image", "assets/chart.png", "image/png")
    )
    assert len(document(image).to_dict()["blocks"]) == 1


def test_missing_image_asset_can_be_recorded_without_inventing_one():
    image = FigureBlock(replace(info("figure"), issues=("missing_image_asset",)))
    assert document(image).to_dict()["blocks"][0]["asset"] is None


def test_table_numbers_and_missing_markers_are_not_rewritten():
    data = json.loads(json.dumps(document(table()).to_dict()))
    cells = data["blocks"][0]["cells"]
    assert cells[3]["text"] == "2,625.21"
    assert cells[5]["text"] == "—"
    assert cells[0]["column_header"] is True
    assert cells[3]["column_header"] is None


def test_merged_headers_and_real_duplicate_values_are_preserved():
    cells = (
        TableCell(0, 1, 0, 2, "经营数据", column_header=True),
        TableCell(1, 2, 0, 1, "10"),
        TableCell(1, 2, 1, 2, "10"),
    )
    saved = document(TableBlock(info("table"), 2, 2, cells)).to_dict()["blocks"][0]
    assert len(saved["cells"]) == 3
    assert saved["cells"][0]["column_end"] == 2


def test_missing_table_structure_remains_explicitly_unknown():
    value = TableBlock(replace(info("table"), issues=("missing_structure",)))
    saved = document(value).to_dict()["blocks"][0]
    assert saved["row_count"] is None
    assert saved["column_count"] is None
    assert saved["cells"] == ()


def test_grid_directory_keeps_structure_and_navigation_role():
    value = replace(table(), info=info("directory", role="toc"))
    saved = document(value).to_dict()["blocks"][0]
    assert saved["kind"] == "table"
    assert saved["info"]["role"] == "toc"
    assert len(saved["cells"]) == 6


@pytest.mark.parametrize(
    "context",
    [RelatedContext(text_ids=("missing",)), RelatedContext(title_ids=("missing",))],
)
def test_dangling_text_or_title_reference_fails(context):
    with pytest.raises(DocumentValidationError, match="关联文本/标题"):
        document(FigureBlock(info("figure"), context=context)).validate()


def test_context_cannot_point_to_another_image_or_table():
    for target in (FigureBlock(info("other")), replace(table(), info=info("other"))):
        image = FigureBlock(
            info("figure"), context=RelatedContext(title_ids=("other",))
        )
        with pytest.raises(DocumentValidationError, match="关联文本/标题"):
            document(target, image).validate()


def test_cross_document_element_is_rejected():
    element = TextBlock(
        replace(info("paragraph"), document_id="another-report"), "正文"
    )
    with pytest.raises(DocumentValidationError, match="其他文档"):
        document(element).validate()


def test_duplicate_block_ids_are_rejected():
    with pytest.raises(DocumentValidationError, match="元素ID重复"):
        document(TextBlock(info("same"), "A"), FigureBlock(info("same"))).validate()


def test_table_cell_cannot_extend_beyond_declared_columns():
    with pytest.raises(DocumentValidationError, match="超出表格边界"):
        document(
            TableBlock(info("table"), 2, 2, (TableCell(0, 1, 1, 3, "错误跨度"),))
        ).validate()


def test_overlapping_spans_fail_even_when_text_is_identical():
    cells = (TableCell(0, 2, 0, 2, "10"), TableCell(1, 2, 1, 2, "10"))
    with pytest.raises(DocumentValidationError, match="坐标重叠"):
        document(TableBlock(info("table"), 2, 2, cells)).validate()


def test_half_open_row_and_column_boundaries_do_not_overlap():
    cells = (
        TableCell(0, 2, 0, 1, "A"),
        TableCell(0, 1, 1, 2, "B"),
        TableCell(1, 2, 1, 2, "C"),
    )
    document(TableBlock(info("table"), 2, 2, cells)).validate()


@pytest.mark.parametrize(
    "region",
    [
        SourceRegion(0),
        SourceRegion(True),
        SourceRegion(41),
        SourceRegion(1, (0, 0, float("nan"), 1)),
        SourceRegion(1, (-0.1, 0, 1, 1)),
        SourceRegion(1, (0.8, 0, 0.2, 1)),
        SourceRegion(1, (0, 0.5, 1, 0.5)),
    ],
)
def test_invalid_pdf_page_or_bbox_cannot_enter_evidence(region):
    with pytest.raises(DocumentValidationError):
        document(
            TextBlock(replace(info("paragraph"), regions=(region,)), "正文")
        ).validate()


def test_known_pdf_page_without_bbox_is_retained():
    saved = document(TextBlock(info("paragraph", page=40), "正文")).to_dict()
    assert saved["blocks"][0]["info"]["regions"][0] == {"page": 40, "bbox": None}


def test_ocr_from_another_page_cannot_be_assigned_to_image():
    image = FigureBlock(
        info("figure", page=40), ocr_spans=(OcrSpan("错误页的标注", SourceRegion(39)),)
    )
    with pytest.raises(DocumentValidationError, match="所属图表"):
        document(image).validate()


def test_multi_page_table_keeps_cell_provenance_on_each_page():
    value = TableBlock(
        replace(info("table"), regions=(SourceRegion(39), SourceRegion(40))),
        2,
        1,
        (
            TableCell(0, 1, 0, 1, "表头", regions=(SourceRegion(39),)),
            TableCell(1, 2, 0, 1, "10", regions=(SourceRegion(40),)),
        ),
    )
    document(value).validate()


def test_numeric_payload_is_not_silently_coerced_to_original_text():
    with pytest.raises(DocumentValidationError, match="原文必须为字符串"):
        document(
            TableBlock(info("table"), 1, 1, (TableCell(0, 1, 0, 1, 2625.21),))
        ).validate()


def test_pdf_file_cannot_masquerade_as_an_image_asset():
    with pytest.raises(DocumentValidationError, match="图像资产"):
        document(
            FigureBlock(
                info("figure"), AssetRef("pdf", "source.pdf", "application/pdf")
            )
        ).validate()
