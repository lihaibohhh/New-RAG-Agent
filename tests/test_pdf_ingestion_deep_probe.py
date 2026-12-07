import pytest

from experiments.pdf_ingestion.deep_probe import fact_matches, geometry_strategy, row_groups


def test_fact_requires_row_and_column_alignment():
    facts = [{"row_key": "A", "header": "Ratio", "value": "0.71"}]
    assert fact_matches([["Company", "Ratio"], ["A", "0.71"]], facts)[0]["correct"]
    assert not fact_matches([["Company", "Ratio"], ["A", "0.62"], ["B", "0.71"]], facts)[0]["correct"]
    assert not fact_matches([["A", "0.71"]], facts)[0]["correct"]


def test_conflicting_rows_do_not_pass_fact_check():
    facts = [{"row_key": "A", "header": "Ratio", "value": "0.71"}]
    assert not fact_matches([["Company", "Ratio"], ["A", "0.71"], ["A", "0.62"]], facts)[0]["correct"]


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(text) + [0, 0]


def test_row_groups_keep_headers_and_all_rows_under_budget():
    cells = [["Company", "Ratio"], ["A", "0.71"], ["B", "0.62"], ["C", "1.08"]]
    groups = row_groups(cells, Tokenizer(), 65)
    assert len(groups) > 1
    assert all("Company" in group and "Ratio" in group for group in groups)
    assert all(len(Tokenizer().encode(group)) <= 65 for group in groups)
    assert sum(group.count("0.71") for group in groups) == 1
    with pytest.raises(ValueError):
        row_groups([["Company", "Ratio"], ["A" * 100, "0.71"]], Tokenizer(), 65)


def test_geometry_ignores_short_header_rectangles():
    class Table:
        bbox = (0, 10, 100, 210)

    class Finder:
        tables = [Table()]
        edges = [{"orientation": "v", "x0": 5, "top": 10, "bottom": 20},
                 {"orientation": "v", "x0": 50, "top": 10, "bottom": 210}]

    class Page:
        def debug_tablefinder(self):
            return Finder()

    assert geometry_strategy(Page())["explicit_vertical_lines"] == [0, 50, 100]


def test_docling_analysis_keeps_document_index_and_repetition(tmp_path):
    from experiments.pdf_ingestion.analyze_docling import analyze
    from experiments.pdf_ingestion.probe import write_json

    table = {"label": "document_index", "self_ref": "#/tables/0", "data": {
        "num_rows": 2, "num_cols": 2, "table_cells": [
            {"start_row_offset_idx": 0, "start_col_offset_idx": 0, "text": "Title"},
            {"start_row_offset_idx": 0, "start_col_offset_idx": 1, "text": "Page"},
            {"start_row_offset_idx": 1, "start_col_offset_idx": 0, "text": "A"},
            {"start_row_offset_idx": 1, "start_col_offset_idx": 1, "text": "6"},
        ]}}
    write_json(tmp_path / "docling_response_001.json", {"upload": "segment.pdf", "response": {
        "documents": [{"content": {"json_content": {"tables": [table]}}}],
        "chunks": [{"raw_text": "Title A", "text": "Context Title A", "num_tokens": 4},
                   {"raw_text": "Title B", "text": "Context Title B", "num_tokens": 4}],
    }})
    write_json(tmp_path / "docling_metrics.json", [{"chunk_id": "merged", "metrics": {"chars": 30, "tokens": 12}}])
    result = analyze(tmp_path, [], Tokenizer())
    assert result["tables"][0]["label"] == "document_index"
    assert result["tables"][0]["header_occurrences_in_chunks"] == 2
    assert result["different_raw_text_count"] == 2
    assert result["normalized"][0]["tokens"] == 12
