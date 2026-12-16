"""结构化原文到检索单元、旧入库契约和文件保存的离线贯通验证。"""

from dataclasses import replace
import json

import pytest

from knowledge.ingestion.document_processing import (
    AssetRef,
    BlockInfo,
    DocumentProcessor,
    DocumentValidationError,
    FigureBlock,
    JsonDocumentStore,
    OcrSpan,
    ParsedDocument,
    RelatedContext,
    SourceRegion,
    TableBlock,
    TableCell,
    TextBlock,
    to_parse_result,
)
from knowledge.ingestion.parsing import parse_result_to_documents


def info(block_id, *, page=40, role="unknown", document_id="report"):
    return BlockInfo(block_id, document_id, (SourceRegion(page),), role=role)


def document(*blocks):
    return ParsedDocument(
        "report", "电力/测试报告.pdf", "fake-parser", tuple(blocks), page_count=40
    )


def table(*, cells=None, role="body"):
    if cells is None:
        cells = (
            TableCell(0, 1, 0, 1, "发行人", column_header=True),
            TableCell(0, 1, 1, 2, "资产总计", column_header=True),
            TableCell(1, 2, 0, 1, "龙源电力"),
            TableCell(1, 2, 1, 2, "2,625.21"),
            TableCell(2, 3, 0, 1, "另一主体"),
            TableCell(2, 3, 1, 2, "2,625.21"),
        )
    return TableBlock(info("table", role=role), 3, 2, cells)


def processor(limit=160, **kwargs):
    # 字符计数仅用于确定性离线测试；正式调用方必须注入真实Tokenizer。
    return DocumentProcessor(count_tokens=len, max_tokens=limit, **kwargs)


def test_small_text_blocks_merge_instead_of_one_index_entry_per_layout_leaf():
    blocks = tuple(TextBlock(info(f"t{i}", role="body"), f"段落{i}") for i in range(20))
    result = processor(500).process(document(*blocks))
    assert len(result.units) == 1
    assert result.units[0].block_ids == tuple(b.info.block_id for b in blocks)
    assert result.document.blocks == blocks


def test_text_split_uses_injected_token_counter_and_preserves_unicode():
    source = "资产🙂增长，保持字段。" * 20

    def counter(text):
        return len(text.encode("utf-8"))

    result = DocumentProcessor(count_tokens=counter, max_tokens=25).process(
        document(TextBlock(info("text"), source))
    )
    assert "".join(u.content for u in result.units) == source
    assert all(counter(u.content) <= 25 for u in result.units)


def test_text_does_not_merge_across_original_pdf_pages():
    result = processor().process(
        document(
            TextBlock(info("a", page=39), "第一段"), TextBlock(info("b"), "第二段")
        )
    )
    assert [u.source_pages for u in result.units] == [(39,), (40,)]


def test_textless_figure_is_retained_and_breaks_text_run_and_legacy_adjacency():
    doc = document(
        TextBlock(info("a"), "图前正文"),
        FigureBlock(info("figure")),
        TextBlock(info("b"), "图后正文"),
    )
    result = processor().process(doc)
    assert result.document == doc
    assert [u.block_ids for u in result.units] == [("a",), ("b",)]
    assert "figure_without_search_text" in {i.code for i in result.issues}
    delivered = parse_result_to_documents(
        to_parse_result(result), original_path="fake.pdf"
    )
    assert all(
        "next_chunk_id" not in d.metadata.extra
        and "previous_chunk_id" not in d.metadata.extra
        for d in delivered
    )


def test_contexts_are_explicit_deduplicated_and_do_not_mutate_original_document():
    title = TextBlock(info("title", role="caption", page=39), "行业主体财务数据")
    note = TextBlock(info("note", role="note", page=39), "单位：亿元")
    original = document(title, note, table())
    links = {"table": RelatedContext(("note", "note"), ("title",))}
    first = processor(256).process(original, contexts=links)
    second = processor(256).process(first.document, contexts=links)
    assert first.units == second.units
    assert first.document.blocks[-1].context == RelatedContext(("note",), ("title",))
    assert original.blocks[-1].context == RelatedContext()
    assert first.document.blocks[-1].cells == original.blocks[-1].cells
    rows = next(u for u in first.units if u.purpose == "table_rows")
    assert rows.source_pages == (40,)
    assert rows.context_source_pages == (39,)
    assert "p39" in rows.content


@pytest.mark.parametrize(
    "links", [{"missing": RelatedContext()}, {"text": RelatedContext()}]
)
def test_context_update_must_target_existing_figure_or_table(links):
    with pytest.raises(DocumentValidationError):
        processor().process(document(TextBlock(info("text"), "正文")), contexts=links)


def test_missing_context_target_is_not_silently_ignored():
    with pytest.raises(DocumentValidationError):
        processor().process(
            document(table()),
            contexts={"table": RelatedContext(title_ids=("missing",))},
        )


def test_nearby_caption_does_not_automatically_become_figure_context():
    result = processor().process(
        document(
            TextBlock(info("title", role="caption"), "很近的标题"),
            FigureBlock(info("figure")),
        )
    )
    assert not any(u.purpose == "figure" for u in result.units)


def test_figure_uses_related_text_title_and_existing_ocr_without_copying_into_raw_block():
    title = TextBlock(info("title", role="caption"), "不同电源装机容量")
    text = TextBlock(info("text"), "包含火电和清洁电源")
    figure = FigureBlock(
        info("figure"),
        AssetRef("img", "assets/figure.png", "image/png"),
        (OcrSpan("2025", SourceRegion(40)),),
        RelatedContext(("text",), ("title",)),
    )
    result = processor(256).process(document(title, text, figure))
    unit = next(u for u in result.units if u.purpose == "figure")
    assert all(
        s in unit.content for s in ("不同电源装机容量", "包含火电和清洁电源", "2025")
    )
    assert result.document.blocks[-1] == figure
    assert unit.asset_ids == ("img",)


def test_long_context_is_shortened_only_in_search_view_with_issue():
    text = TextBlock(info("context"), "长上下文" * 100)
    figure = FigureBlock(info("figure"), context=RelatedContext(text_ids=("context",)))
    result = processor(80, context_max_tokens=20).process(document(text, figure))
    assert any(i.code == "context_view_shortened" for i in result.issues)
    assert result.document.blocks[0].text == text.text
    assert all(len(u.content) <= 80 for u in result.units)


def test_table_has_overview_and_row_groups_with_single_header_and_all_values():
    source = table()
    result = processor(140).process(document(source))
    assert sum(u.purpose == "table_overview" for u in result.units) == 1
    rows = [u for u in result.units if u.purpose == "table_rows"]
    assert rows
    assert all(u.content.count("资产总计") == 1 for u in rows)
    assert sum(u.content.count("2,625.21") for u in rows) == 2
    assert all(len(u.content) <= 140 for u in result.units)
    assert result.document.blocks[0].cells == source.cells


def test_repeated_native_headers_collapse_only_in_search_view():
    source = TableBlock(
        info("table"),
        4,
        1,
        (
            TableCell(0, 1, 0, 1, "指标", column_header=True),
            TableCell(1, 2, 0, 1, "10"),
            TableCell(2, 3, 0, 1, "指标", column_header=True),
            TableCell(3, 4, 0, 1, "20"),
        ),
    )
    result = processor(200).process(document(source))
    assert all(u.content.count("指标") == 1 for u in result.units)
    assert result.document.blocks[0].cells == source.cells
    assert len(result.document.blocks[0].cells) == 4


def test_identical_header_words_in_different_columns_are_not_deduplicated():
    source = TableBlock(
        info("table"),
        2,
        2,
        (
            TableCell(0, 1, 0, 1, "金额", column_header=True),
            TableCell(0, 1, 1, 2, "金额", column_header=True),
            TableCell(1, 2, 0, 1, "10"),
            TableCell(1, 2, 1, 2, "20"),
        ),
    )
    result = processor(200).process(document(source))
    assert all(u.content.count("金额") == 2 for u in result.units)


def test_cross_row_subject_and_values_stay_in_same_atomic_group():
    source = TableBlock(
        info("table"),
        3,
        2,
        (
            TableCell(0, 1, 0, 2, "经营数据", column_header=True),
            TableCell(1, 3, 0, 1, "同一主体"),
            TableCell(1, 2, 1, 2, "10"),
            TableCell(2, 3, 1, 2, "12"),
        ),
    )
    result = processor(180).process(document(source))
    rows = [u for u in result.units if u.purpose == "table_rows"]
    assert len(rows) == 1
    assert rows[0].row_range == (1, 3)
    assert all(s in rows[0].content for s in ("同一主体", "10", "12"))


def test_oversized_row_keeps_raw_cells_and_reports_missing_row_entry():
    source = TableBlock(info("table"), 1, 1, (TableCell(0, 1, 0, 1, "超长内容" * 100),))
    result = processor(64).process(document(source))
    assert [u.purpose for u in result.units] == ["table_overview"]
    assert any(i.code == "table_row_not_indexed" for i in result.issues)
    assert result.document.blocks[0].cells == source.cells


def test_long_merged_category_retains_all_row_entries_without_rewriting_parent():
    source = TableBlock(info("table"), 13, 2, (
        TableCell(0, 1, 0, 1, "类别", column_header=True),
        TableCell(0, 1, 1, 2, "数值", column_header=True),
        TableCell(1, 13, 0, 1, "同一主体"),
        *(TableCell(row, row + 1, 1, 2, f"指标{row}") for row in range(1, 13)),
    ))
    result = processor(180).process(document(source))
    rows = [unit for unit in result.units if unit.purpose == "table_rows"]
    covered = {row for unit in rows for row in range(*unit.row_range)}
    assert covered == set(range(1, 13))
    assert all("同一主体" in unit.content and len(unit.content) <= 180 for unit in rows)
    assert all(f"指标{row}" in "\n".join(unit.content for unit in rows) for row in range(1, 13))
    assert result.document.blocks[0].cells == source.cells


def test_sparse_oversized_span_keeps_one_diagnostic_without_expanding_empty_rows():
    source = TableBlock(info("table"), 1000000000, 1,
                        (TableCell(0, 1000000000, 0, 1, "超长内容" * 100),))
    result = processor(80).process(document(source))
    assert [unit.purpose for unit in result.units] == ["table_overview"]
    assert sum(issue.code == "table_row_not_indexed" for issue in result.issues) == 1
    assert result.document.blocks[0].cells == source.cells


def test_missing_header_is_not_inferred_from_first_row():
    result = processor().process(
        document(TableBlock(info("table"), 1, 1, (TableCell(0, 1, 0, 1, "金额"),)))
    )
    assert any(i.code == "table_headers_unknown" for i in result.issues)
    assert result.document.blocks[0].cells[0].column_header is None
    assert any(u.row_range == (0, 1) for u in result.units)


def test_grid_directory_is_omitted_from_retrieval_but_keeps_raw_structure():
    result = processor(200).process(document(table(role="toc")))
    assert result.units == ()
    assert to_parse_result(result).chunks == ()
    assert isinstance(result.document.blocks[0], TableBlock)


def test_image_directory_keeps_context_without_generating_an_image_entry():
    text = TextBlock(info("text"), "1.1 SPD定义与要素")
    figure = FigureBlock(
        info("toc", role="toc"), context=RelatedContext(text_ids=("text",))
    )
    result = processor().process(document(text, figure))
    assert all(u.purpose == "text" for u in result.units)
    assert result.document.blocks[1] == figure
    assert any(
        i.block_id == "toc" and i.code == "navigation_omitted" for i in result.issues
    )


def test_empty_navigation_is_retained_and_intentionally_omitted():
    result = processor().process(document(TableBlock(info("toc", role="toc"))))
    assert len(result.document.blocks) == 1
    assert result.units == ()
    assert any(i.code == "navigation_omitted" for i in result.issues)


def test_furniture_remains_in_raw_document_but_is_not_independently_indexed():
    source = TextBlock(info("footer", role="furniture"), "重复出版机构")
    result = processor().process(document(source))
    assert result.document.blocks == (source,)
    assert result.units == ()


def test_bridge_keeps_references_and_row_ranges_through_existing_metadata_filter():
    title = TextBlock(info("title", page=39, role="caption"), "财务表")
    result = processor(200).process(
        document(title, table()),
        contexts={"table": RelatedContext(title_ids=("title",))},
    )
    converted = parse_result_to_documents(
        to_parse_result(result), original_path="fake.pdf"
    )
    rows = next(d for d in converted if d.metadata.extra["entry_role"] == "table_rows")
    extra = rows.metadata.to_storage_dict()
    assert json.loads(extra["block_ids_json"]) == ["table"]
    assert json.loads(extra["context_title_ids_json"]) == ["title"]
    assert json.loads(extra["context_source_pages_json"]) == [39]
    assert extra["row_start"] == 1 and extra["row_end"] == 3
    assert rows.metadata.source_pages == (40,)


def test_bridge_preserves_explicit_industry_parser_version_and_source_issues():
    source = replace(table(), info=replace(table().info, issues=("期间尚未关联",)))
    doc = replace(document(source), industry="电力", parser_version="test-version")
    result = processor().process(doc)
    assert any(
        i.code == "source_issue" and i.message == "期间尚未关联" for i in result.issues
    )
    legacy = to_parse_result(result)
    assert any("期间尚未关联" in warning for warning in legacy.warnings)
    documents = parse_result_to_documents(legacy, original_path="fake.pdf")
    assert all(d.metadata.industry == "电力" for d in documents)
    assert all(d.metadata.extra["parser_version"] == "test-version" for d in documents)


def test_unit_ids_are_reproducible_and_scoped_by_document():
    a = document(table())
    b = replace(
        a,
        document_id="other",
        blocks=(replace(table(), info=info("table", document_id="other")),),
    )
    p = processor()
    assert p.process(a).units == p.process(a).units
    assert {u.unit_id for u in p.process(a).units}.isdisjoint(
        u.unit_id for u in p.process(b).units
    )


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_budget_rejected(limit):
    with pytest.raises(ValueError):
        processor(limit)


def test_budget_too_small_for_one_character_fails_without_looping():
    p = DocumentProcessor(
        count_tokens=lambda text: len(text.encode("utf-8")), max_tokens=1
    )
    with pytest.raises(ValueError, match="一个原文字符"):
        p.process(document(TextBlock(info("text"), "🙂")))


def test_document_and_assets_round_trip_as_typed_objects(tmp_path):
    root = tmp_path / "evidence"
    store = JsonDocumentStore(root)
    assert not root.exists()
    asset = store.save_asset(
        b"fixture-image-bytes", media_type="image/png", width_px=20, height_px=10
    )
    raw = store.save_asset(b'{"native":true}', media_type="application/json")
    title = TextBlock(info("title", role="caption"), "图表题注")
    doc = replace(
        document(
            title,
            table(),
            FigureBlock(
                info("figure"),
                asset,
                (OcrSpan("2025", SourceRegion(40, (0.1, 0.1, 0.2, 0.2))),),
                RelatedContext(title_ids=("title",)),
            ),
        ),
        raw_parse_asset=raw,
    )
    path = store.save(doc)
    loaded = store.load(doc.document_id)
    assert loaded == doc
    assert isinstance(loaded.blocks[1], TableBlock)
    assert isinstance(loaded.blocks[2], FigureBlock)
    assert store.load_asset(asset) == b"fixture-image-bytes"
    assert store.load_asset(raw) == b'{"native":true}'
    assert path.is_relative_to(root)


def test_asset_deduplication_and_hash_check(tmp_path):
    store = JsonDocumentStore(tmp_path)
    a = store.save_asset(b"same", media_type="image/png")
    b = store.save_asset(b"same", media_type="image/png")
    assert a == b
    assert len(list((tmp_path / "assets").iterdir())) == 1
    (tmp_path / a.storage_key).write_bytes(b"changed")
    with pytest.raises(DocumentValidationError, match="哈希"):
        store.load_asset(a)


def test_invalid_asset_dimensions_fail_before_writing(tmp_path):
    root = tmp_path / "evidence"
    with pytest.raises(DocumentValidationError):
        JsonDocumentStore(root).save_asset(b"bytes", media_type="image/png", width_px=0)
    assert not root.exists()


def test_asset_path_cannot_escape_store(tmp_path):
    store = JsonDocumentStore(tmp_path / "evidence")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="超出"):
        store.load_asset(AssetRef("bad", "../outside.txt", "image/png"))


def test_saved_unknown_block_kind_is_rejected(tmp_path):
    store = JsonDocumentStore(tmp_path)
    path = store.save(document(TextBlock(info("text"), "正文")))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["blocks"][0]["kind"] = "unsupported"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="未知"):
        store.load("report")
