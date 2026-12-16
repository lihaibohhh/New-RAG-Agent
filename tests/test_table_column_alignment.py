"""真实扩样暴露的整行列编号循环错位，以及歧义拒绝回归。"""

from collections import Counter
from copy import deepcopy

from knowledge.ingestion.infrastructure.parsing.docling_repairs import (
    realign_column_cycles,
)


def sample(rows=2):
    def cell(text, row, col, physical, header=False):
        return {
            "text": text,
            "start_row_offset_idx": row,
            "end_row_offset_idx": row + 1,
            "start_col_offset_idx": col,
            "end_col_offset_idx": col + 1,
            "column_header": header,
            "bbox": {
                "l": physical - 4,
                "r": physical + 4,
                "t": row * 10,
                "b": row * 10 + 8,
                "coord_origin": "TOPLEFT",
            },
        }

    cells = [cell(f"header{i}", 0, i, x, True) for i, x in enumerate((10, 50, 90))]
    for row in range(1, rows + 1):
        cells.extend(
            [
                cell(f"name{row}", row, 2, 10),
                cell(str(row * 100), row, 0, 50),
                cell(str(row * 200), row, 1, 90),
            ]
        )
    return {
        "pages": {"1": {"size": {"height": 100}}},
        "tables": [
            {
                "self_ref": "#/tables/0",
                "prov": [
                    {
                        "page_no": 1,
                        "bbox": {
                            "l": 0,
                            "r": 100,
                            "t": 0,
                            "b": 90,
                            "coord_origin": "TOPLEFT",
                        },
                    }
                ],
                "data": {"num_rows": rows + 1, "num_cols": 3, "table_cells": cells},
            }
        ],
    }


def test_repeated_cycle_aligns_to_headers_without_changing_text_geometry_or_input_proof():
    native = sample()
    original = deepcopy(native)
    records = realign_column_cycles(native)
    assert len(records) == 1 and records[0]["supporting_rows"] == 2
    cells = native["tables"][0]["data"]["table_cells"]
    assert Counter(c["text"] for c in cells) == Counter(
        c["text"] for c in original["tables"][0]["data"]["table_cells"]
    )
    assert next(c for c in cells if c["text"] == "name1")["start_col_offset_idx"] == 0
    assert next(c for c in cells if c["text"] == "100")["start_col_offset_idx"] == 1
    assert records[0]["changes"][0]["original_cell"]["start_col_offset_idx"] == 2
    assert all(
        change["original_cell"]["bbox"] == change["aligned_cell"]["bbox"]
        for change in records[0]["changes"]
    )
    assert realign_column_cycles(native) == []


def test_single_row_is_not_enough_to_infer_permutation():
    native = sample(rows=1)
    original = deepcopy(native)
    assert realign_column_cycles(native) == [] and native == original


def test_merged_text_crossing_columns_and_duplicate_positions_are_not_guessed():
    for invalid in ("wide", "same_center", "merged"):
        native = sample()
        for cell in native["tables"][0]["data"]["table_cells"]:
            if cell["column_header"] or not cell["text"].startswith("name"):
                continue
            if invalid == "wide":
                cell["bbox"].update(l=0, r=100)
            elif invalid == "same_center":
                cell["bbox"].update(l=46, r=54)
            else:
                cell["end_col_offset_idx"] = 3
                cell["start_col_offset_idx"] = 1
        original = deepcopy(native)
        assert realign_column_cycles(native) == [] and native == original
