"""隔离修复的歧义拒绝、原始证据保全与多子图回归。"""
from copy import deepcopy

import pytest

from tests.manual.docling_validation.repairs import (
    picture_parent_decisions, restore_spanning_matches,
)
from tests.manual.docling_validation.run_conversion import _attach_picture_refs


def matching_fixture():
    cells = [{"cell_id": 1, "row_id": 1, "column_id": 0,
              "rowspan_val": 3, "bbox": [0, 0, 20, 5]}]
    tokens = [{"id": 9, "text": "Category X", "bbox": [5, 18, 15, 22]}]
    matches = {}
    for row in range(1, 4):
        cells.append({"cell_id": 10 + row, "row_id": row, "column_id": 1,
                      "bbox": [30, row * 10 - 2, 40, row * 10 + 2]})
        tokens.append({"id": 10 + row, "text": str(row),
                       "bbox": [30, row * 10 - 2, 40, row * 10 + 2]})
        matches[str(10 + row)] = [{"table_cell_id": 10 + row, "iopdf": 1.0}]
    return {"table_cells": cells, "pdf_cells": tokens, "matches": matches}


def test_restore_existing_span_without_mutation_or_label_specific_rule():
    original = matching_fixture()
    saved = deepcopy(original)
    result, audit = restore_spanning_matches(original)
    assert original == saved
    assert result["matches"]["9"] == [{"table_cell_id": 1, "iopdf": 1.0}]
    assert result["table_cells"][0]["rowspan_val"] == 3
    assert result["table_cells"][1:] == original["table_cells"][1:]
    assert audit[0]["original_cell"] == original["table_cells"][0]
    assert audit[0]["anchor_rows"] == [1, 2, 3]
    assert restore_spanning_matches(result) == (result, [])


@pytest.mark.parametrize("ambiguity", ["two_cells", "two_tokens", "missing_row", "wrong_column", "huge_span"])
def test_ambiguous_or_incomplete_evidence_abstains(ambiguity):
    original = matching_fixture()
    if ambiguity == "two_cells":
        original["table_cells"].append({**original["table_cells"][0], "cell_id": 2})
    elif ambiguity == "two_tokens":
        original["pdf_cells"].append({**original["pdf_cells"][0], "id": 8})
    elif ambiguity == "missing_row":
        original["matches"].pop("12")
    elif ambiguity == "huge_span":
        original["table_cells"][0]["rowspan_val"] = 1000000000
    else:
        original["pdf_cells"][0]["bbox"] = [60, 18, 70, 22]
    result, audit = restore_spanning_matches(original)
    assert result == original and not audit


def picture(identifier, box, confidence):
    return {"id": identifier, "bbox": box, "confidence": confidence}


def test_two_independent_subfigures_keep_both_and_archive_parent():
    parent = picture(0, [0, 0, 100, 100], .60)
    left = picture(1, [0, 0, 48, 100], .80)
    right = picture(2, [52, 0, 100, 100], .82)
    decisions = picture_parent_decisions([parent, left, right], [])
    assert len(decisions) == 1
    assert decisions[0]["parent"] == parent
    assert decisions[0]["child_ids"] == [1, 2]
    assert decisions[0]["reason"] == "independent_subfigures"


def test_picture_table_conflict_allows_single_tight_child():
    parent = picture(0, [0, 0, 100, 100], .60)
    child = picture(1, [10, 10, 90, 45], .70)
    decision = picture_parent_decisions([parent, child], [{"bbox": [0, 60, 100, 90]}])
    assert decision[0]["reason"] == "separate_table_inside_parent"
    assert decision[0]["child_ids"] == [1]


@pytest.mark.parametrize("kind", ["confident_parent", "overlapping_children", "single_child"])
def test_composite_or_insufficient_evidence_keeps_parent(kind):
    parent = picture(0, [0, 0, 100, 100], .9 if kind == "confident_parent" else .6)
    children = [picture(1, [0, 0, 70, 100], .8)]
    if kind != "single_child":
        children.append(picture(2, [30 if kind == "overlapping_children" else 72, 0, 100, 100], .82))
    assert picture_parent_decisions([parent, *children], []) == []


def test_invalid_coordinates_fail_explicitly():
    with pytest.raises(ValueError, match="有限"):
        picture_parent_decisions([picture(0, [0, 0, float("nan"), 10], .8)], [])


def test_archived_children_resolve_to_native_picture_references():
    native = {"pages": {"1": {"size": {"height": 100}}}, "pictures": [
        {"self_ref": "#/pictures/0", "prov": [{"page_no": 1, "bbox": {
            "l": 10, "t": 90, "r": 45, "b": 10, "coord_origin": "BOTTOMLEFT",
        }}]},
    ]}
    audit = {"pictures": [{"page": 1, "children": [
        picture(8, {"l": 10, "t": 10, "r": 45, "b": 90, "coord_origin": "TOPLEFT"}, .8),
    ]}]}
    _attach_picture_refs(native, audit)
    assert audit["pictures"][0]["selected_child_refs"] == ["#/pictures/0"]
    native["pictures"].append({**native["pictures"][0], "self_ref": "#/pictures/1"})
    with pytest.raises(RuntimeError, match="唯一"):
        _attach_picture_refs(native, audit)
