import pytest

from experiments.pdf_ingestion.holdout_benchmark import supports
from experiments.pdf_ingestion.structured import Evidence, picture_text, table_entries, table_matrix


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(text) + [0, 0]


def cell(text, row, col, *, end_col=None, header=False):
    return {"text": text, "start_row_offset_idx": row, "end_row_offset_idx": row + 1,
            "start_col_offset_idx": col, "end_col_offset_idx": end_col or col + 1,
            "column_header": header}


def test_multilevel_headers_stay_with_values_and_parent():
    original = {"data": {"num_rows": 4, "num_cols": 3, "table_cells": [
        cell("Company", 0, 0, header=True), cell("2025", 0, 1, end_col=3, header=True),
        cell("Company", 1, 0, header=True), cell("Revenue", 1, 1, header=True),
        cell("Profit", 1, 2, header=True), cell("A", 2, 0), cell("100", 2, 1),
        cell("20", 2, 2), cell("B", 3, 0), cell("200", 3, 1), cell("30", 3, 2)]}}
    evidence = Evidence("parent", "test.pdf", [4], "table", original)
    entries = table_entries(evidence, Tokenizer(), 100)
    assert evidence.original == original
    assert all(entry.evidence_id == "parent" for entry in entries)
    assert any("2025 / Profit=20" in entry.content and "Company=A" in entry.content for entry in entries)
    assert all(len(Tokenizer().encode(entry.content)) <= 100 for entry in entries)
    assert set(row for entry in entries for row in entry.rows) == {2, 3}


def test_missing_header_is_recorded_not_guessed():
    original = {"data": {"num_rows": 1, "num_cols": 2,
                         "table_cells": [cell("A", 0, 0), cell("100", 0, 1)]}}
    evidence = Evidence("parent", "test.pdf", [4], "table", original)
    assert table_entries(evidence, Tokenizer(), 100) == []
    assert evidence.issues == ["missing_explicit_column_header"]


def test_overlapping_cells_are_rejected():
    with pytest.raises(ValueError, match="冲突"):
        table_matrix({"data": {"num_rows": 1, "num_cols": 2,
                      "table_cells": [cell("A", 0, 0, end_col=2), cell("B", 0, 1)]}})


def test_picture_search_uses_geometry_not_answers():
    prov = {"page_no": 1, "bbox": {"l": 10, "r": 90, "t": 10, "b": 70, "coord_origin": "TOPLEFT"}}
    caption = {"page_no": 1, "bbox": {"l": 20, "r": 80, "t": 71, "b": 75, "coord_origin": "TOPLEFT"}}
    document = {"pages": {"1": {"size": {"width": 100, "height": 100}}},
                "texts": [{"text": "Observed chart title", "label": "caption", "prov": [caption]}]}
    assert picture_text({"prov": [prov]}, document) == "Observed chart title"


def test_evidence_support_does_not_match_other_row():
    case = {"row_key": "A", "header": "Profit", "value": "20"}
    assert not supports("Company | Profit\nA | 30\nB | 20", case)
    assert supports("Company=A;Profit=20", case)


def test_visual_overlap_excludes_logo_and_converts_bottom_origin():
    from experiments.pdf_ingestion.holdout_report import overlap

    gold = [0.2, 0.2, 0.8, 0.8]
    logo = {"bbox": {"l": 0, "r": 10, "t": 0, "b": 10, "coord_origin": "TOPLEFT"}}
    chart = {"bbox": {"l": 20, "r": 80, "t": 80, "b": 20, "coord_origin": "BOTTOMLEFT"}}
    assert overlap(logo, gold, 100, 100) == 0
    assert overlap(chart, gold, 100, 100) == pytest.approx(1)


def test_report_restores_scalar_storage_page_metadata():
    from experiments.pdf_ingestion.holdout_report import normalize_metadata

    result = normalize_metadata({"page": 25, "source_pages": "25,26", "evidence_id": "parent"})
    assert result["source_page"] == 25
    assert result["source_pages"] == [25, 26]
    assert result["evidence_id"] == "parent"


def test_document_index_never_becomes_table_entry(monkeypatch):
    from experiments.pdf_ingestion.structured import from_document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    monkeypatch.setattr(RecursiveCharacterTextSplitter, "from_huggingface_tokenizer",
                        staticmethod(lambda *args, **kwargs: object()))

    table = {"label": "document_index", "self_ref": "#/tables/0", "prov": [{"page_no": 1}],
             "data": {"num_rows": 2, "num_cols": 2,
             "table_cells": [cell("Heading", 0, 0, header=True), cell("Page", 0, 1, header=True),
                             cell("A", 1, 0), cell("6", 1, 1)]}}
    evidence, entries = from_document({"tables": [table]}, source_file="report.pdf", page_offset=3,
                                      prefix="sample:4", tokenizer=Tokenizer(), budget=100)
    assert evidence[0].role == "document_index"
    assert evidence[0].source_pages == [4]
    assert entries == []
    assert "A" in evidence[0].text
