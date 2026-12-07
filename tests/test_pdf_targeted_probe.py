from copy import deepcopy
from dataclasses import asdict

from experiments.pdf_ingestion.structured import Evidence
from experiments.pdf_ingestion.targeted_representation import (
    Schema, directory_groups, picture_links, resolve_schema, schema_entries, suspicious_header,
)


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return [*text, 0, 0]


def table(page=1, *, bad=False, filename="test.pdf"):
    rows = [["Company", "Rate", "Capacity"], ["A", "88.15%", "7169.50"]]
    if bad:
        rows = [rows[1], ["B", "90.00%", "1000.00"]]
    cells = []
    for row_index, row in enumerate(rows):
        for column, text in enumerate(row):
            cells.append({"text": text, "start_row_offset_idx": row_index, "end_row_offset_idx": row_index + 1,
                "start_col_offset_idx": column, "end_col_offset_idx": column + 1,
                "column_header": row_index == 0 and (not bad or column != 0),
                "bbox": {"l": column * 30 + 1, "r": column * 30 + 20}})
    return Evidence(f"table:{page}", filename, [page], "table",
                    {"data": {"num_rows": 2, "num_cols": 3, "table_cells": cells}})


def test_continuation_preserves_first_data_row_and_original_cells():
    original = table()
    schema, _ = resolve_schema(original, 100, [])
    continuation = table(2, bad=True)
    snapshot = deepcopy(continuation.original)
    inherited, decision = resolve_schema(continuation, 100, [schema])
    assert decision["decision"] == "inherited"
    entries, issues = schema_entries(continuation, inherited, Tokenizer(), 100)
    assert any("Company=A" in item["content"] and "Capacity=7169.50" in item["content"] for item in entries)
    assert continuation.original == snapshot
    assert not issues


def test_inheritance_rejects_page_gaps_other_sources_and_geometry_mismatch():
    schema, _ = resolve_schema(table(), 100, [])
    for bad in (table(3, bad=True), table(2, bad=True, filename="other.pdf")):
        assert resolve_schema(bad, 100, [schema])[0] is None
    shifted = Schema(schema.evidence_id, schema.source_file, 1, schema.labels, [0.2, 0.5, 0.8], schema.origin_id)
    assert resolve_schema(table(2, bad=True), 100, [shifted])[0] is None


def test_valid_headers_are_never_replaced_by_previous_table_schema():
    previous = Schema("unrelated", "test.pdf", 1, ["Wrong"] * 3, [0.01, 0.31, 0.61], "unrelated")
    schema, decision = resolve_schema(table(2), 100, [previous])
    assert decision["decision"] == "explicit_headers"
    assert schema.labels == ["Company", "Rate", "Capacity"]


def test_numeric_year_headers_are_not_suspicious_data():
    value = table()
    value.original["data"]["table_cells"][1]["text"] = "2024"
    value.original["data"]["table_cells"][2]["text"] = "2025"
    assert not suspicious_header(value.original)


def text(identifier, value, role, bbox=None):
    original = {"self_ref": identifier}
    if bbox:
        original["prov"] = [{"page_no": 1, "bbox": dict(zip(("l", "t", "r", "b"), bbox), coord_origin="TOPLEFT")}]
    return Evidence(identifier, "test.pdf", [1], role, original, value)


def test_directory_groups_keep_chapter_and_child_relationships():
    values = [text("toc", "目录", "section_header"), text("first", "◆ Market", "list_item"),
              text("a", "Demand", "list_item"), text("b", "Supply", "list_item"),
              text("second", "◆ Companies", "list_item"), text("c", "A", "list_item")]
    groups = directory_groups(values, Tokenizer(), 100)
    assert len(groups) == 2
    assert groups[0]["member_ids"] == ["first", "a", "b"]
    assert "Demand" in groups[0]["content"] and "Supply" in groups[0]["content"]
    assert all(item["role"] == "document_index" for item in groups)
    assert directory_groups(values[1:], Tokenizer(), 100) == []


def test_picture_links_add_title_even_if_existing_caption_is_only_source():
    picture = text("picture", "", "picture", [10, 30, 90, 90])
    picture.assets = ["asset.png"]
    picture.original["captions"] = [{"$ref": "source"}]
    source = text("source", "Data source", "caption", [10, 91, 90, 93])
    title = text("title", "表 2 Robot companies", "caption", [10, 26, 90, 28])
    far = text("far", "Unrelated chart", "text", [10, 1, 90, 5])
    logo = text("logo", "", "picture", [1, 1, 5, 5])
    logo.assets = ["logo.png"]
    links = picture_links([picture, source, title, far, logo], {("test.pdf", 1): (100, 100)})
    assert {(link["from"], link["to"]) for link in links} == {("source", "picture"), ("title", "picture")}


def test_native_bands_preserve_header_and_last_row():
    from experiments.pdf_ingestion.region_probe import native_bands

    words = [[0, 1, 10, 9, "Period"], [30, 1, 40, 9, "CAGR"],
             [0, 11, 10, 19, "2019-2024"], [30, 11, 40, 19, "7.7%"],
             [0, 21, 10, 29, "2024-2030E"], [30, 21, 40, 29, "13.9%"]]
    matrix, _ = native_bands(words, [0, 10, 20, 30])
    assert matrix == [["Period", "CAGR"], ["2019-2024", "7.7%"], ["2024-2030E", "13.9%"]]
    assert native_bands([*words, [10, 11, 15, 19, "extra"]], [0, 10, 20, 30])[0] == []


def test_raw_cell_audit_rejects_subject_value_mismatch():
    from experiments.pdf_ingestion.targeted_report import cell_support

    original = table()
    case = {"source_file": "test.pdf", "page": 1, "row_key": "A", "header": "Capacity", "value": "7169.50"}
    assert cell_support(case, [asdict(original)], {}, False)
    assert cell_support({**case, "value": "1000.00"}, [asdict(original)], {}, False) == []
