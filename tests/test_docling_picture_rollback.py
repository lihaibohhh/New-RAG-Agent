"""拆图失败必须从源文件撤回一次，保留表格修复及真实失败信号。"""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge.ingestion.infrastructure.parsing import docling_converter as conversion
from tests.test_table_column_alignment import sample


def picture(identifier, left=10, right=45):
    return {"self_ref": f"#/pictures/{identifier}", "prov": [{"page_no": 1, "bbox": {
        "l": left, "t": 90, "r": right, "b": 10, "coord_origin": "BOTTOMLEFT",
    }}]}


def native(pictures):
    return {**sample(), "pictures": pictures, "texts": [{"text": "原始题注和正文"}]}


class Converter:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def convert(self, source):
        self.calls.append((source, source.read_bytes()))
        value = self.outputs[len(self.calls) - 1]
        if isinstance(value, Exception):
            raise value
        status, document = value
        return SimpleNamespace(status=SimpleNamespace(value=status), document=SimpleNamespace(
            model_dump=lambda **kwargs: deepcopy(document),
        ))


@pytest.fixture
def setup_conversion(monkeypatch, tmp_path):
    events = []
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF-unchanged-source")

    @contextmanager
    def instrument(mode, audit, stages, *, split_pictures=True):
        events.append(("enter", mode, split_pictures))
        if stages is not None:
            stages.append({"stage": "layout", "page": 1})
        if split_pictures and mode in {"both", "pictures"}:
            audit["pictures"].append({"page": 1, "parent": {"id": 0}, "children": [
                {"id": 1, "bbox": {"l": 10, "t": 10, "r": 45, "b": 90}},
                {"id": 2, "bbox": {"l": 55, "t": 10, "r": 90, "b": 90}},
            ]})
        try:
            yield
        finally:
            events.append(("exit", mode, split_pictures))

    monkeypatch.setattr(conversion, "_instrument", instrument)
    return source, events


def test_successful_split_stays_enabled_and_needs_no_reconversion(setup_conversion):
    source, events = setup_conversion
    source_native = native([picture(0), picture(1, 55, 90)])
    converter = Converter([("success", source_native)])
    result, audit = conversion.convert_with_repairs(converter, source, mode="both")
    assert len(converter.calls) == 1
    assert result["pictures"] == source_native["pictures"]
    assert audit["pictures"][0]["selected_child_refs"] == ["#/pictures/0", "#/pictures/1"]
    assert audit["picture_strategy"] == "verified_split" and "picture_fallback" not in audit
    assert events == [("enter", "both", True), ("exit", "both", True)]


@pytest.mark.parametrize("first_pictures,count", [
    ([picture(0, 0, 100)], 0),
    ([picture(0), picture(1), picture(2, 55, 90)], 2),
])
def test_missing_or_ambiguous_child_reconverts_source_and_preserves_tables(
    setup_conversion, first_pictures, count,
):
    source, events = setup_conversion
    first = native(first_pictures)
    restored = native([picture(0, 0, 100)])
    saved = deepcopy(restored)
    converter = Converter([("success", first), ("success", restored)])
    result, audit = conversion.convert_with_repairs(converter, source, mode="both", versions={"fixture": "1"})
    assert converter.calls == [(source, b"%PDF-unchanged-source")] * 2
    assert source.read_bytes() == b"%PDF-unchanged-source"
    assert restored == saved  # 失败尝试不能污染第二次输入或复用半修复文档。
    assert result["pictures"] == saved["pictures"] and result["texts"] == saved["texts"]
    assert not audit["pictures"] and audit["picture_strategy"] == "docling_native_fallback"
    assert audit["picture_fallback"]["candidate_count"] == count
    assert audit["picture_fallback"]["attempted_picture_repairs"][0]["children"]
    assert audit["versions"] == {"fixture": "1"}
    assert len(audit["tables"]) == 1
    assert audit["tables"][0]["changes"][0]["method"] == "header_anchored_column_cycle"
    cell = next(c for c in result["tables"][0]["data"]["table_cells"] if c["text"] == "name1")
    assert cell["start_col_offset_idx"] == 0
    assert events == [("enter", "both", True), ("exit", "both", True),
                      ("enter", "both", False), ("exit", "both", False)]


@pytest.mark.parametrize("failure", [RuntimeError("model_failed"), TimeoutError("timeout")])
def test_unrelated_conversion_errors_are_not_treated_as_picture_rollback(setup_conversion, failure):
    source, _ = setup_conversion
    converter = Converter([failure])
    with pytest.raises(type(failure)):
        conversion.convert_with_repairs(converter, source, mode="both")
    assert len(converter.calls) == 1


@pytest.mark.parametrize("fail_on_fallback", [False, True])
def test_incomplete_docling_result_never_becomes_success(setup_conversion, fail_on_fallback):
    source, _ = setup_conversion
    outputs = [("success", native([picture(0, 0, 100)]))] if fail_on_fallback else []
    outputs.append(("partial_success", native([])))
    converter = Converter(outputs)
    with pytest.raises(RuntimeError, match="未完整转换"):
        conversion.convert_with_repairs(converter, source, mode="both")
    assert len(converter.calls) == (2 if fail_on_fallback else 1)


def test_table_audit_failure_does_not_disable_table_safeguard(setup_conversion, monkeypatch):
    source, _ = setup_conversion
    converter = Converter([("success", native([]))])

    def broken_tables(*args, **kwargs):
        raise RuntimeError("修复审计无法唯一关联到最终表格")

    monkeypatch.setattr(conversion, "complete_repairs", broken_tables)
    with pytest.raises(RuntimeError, match="最终表格"):
        conversion.convert_with_repairs(converter, source, mode="both")
    assert len(converter.calls) == 1


def test_rollback_is_bounded_even_if_reference_error_recurs(setup_conversion, monkeypatch):
    source, _ = setup_conversion
    converter = Converter([("success", native([]))] * 2)

    def unresolved(*args, **kwargs):
        raise conversion.PictureAssociationError(page=1, child_id=1, candidate_count=0)

    monkeypatch.setattr(conversion, "complete_repairs", unresolved)
    with pytest.raises(conversion.PictureAssociationError):
        conversion.convert_with_repairs(converter, source, mode="both")
    assert len(converter.calls) == 2


def test_baseline_keeps_native_figures_without_creating_split_audit(setup_conversion):
    source, _ = setup_conversion
    original = native([picture(0, 0, 100)])
    result, audit = conversion.convert_with_repairs(Converter([("success", original)]), source, mode="baseline")
    assert result == original and not audit["pictures"] and not audit["tables"]
    assert audit["picture_strategy"] == "docling_native"


def test_diagnostic_stages_distinguish_original_and_restored_attempts(setup_conversion):
    source, _ = setup_conversion
    converter = Converter([("success", native([picture(0, 0, 100)]))] * 2)
    stages = []
    conversion.convert_with_repairs(converter, source, mode="both", stages=stages)
    assert [s["conversion_attempt"] for s in stages] == [1, 2]
    assert [s["picture_split_enabled"] for s in stages] == [True, False]


def test_real_page_twelve_failure_restores_both_child_regions(monkeypatch, tmp_path):
    fixture = json.loads((Path(__file__).parent / "fixtures/docling_picture_rollback.json").read_text(encoding="utf-8"))
    source = tmp_path / "failed-segment.pdf"
    source.write_bytes(b"%PDF-coordinate-fixture")

    @contextmanager
    def instrument(mode, audit, stages, *, split_pictures=True):
        if split_pictures:
            audit["pictures"].append(deepcopy(fixture["decision"]))
        yield

    monkeypatch.setattr(conversion, "_instrument", instrument)
    outputs = [("success", {"pages": {"6": {"size": fixture["page_size"]}},
                            "tables": [], "pictures": fixture[key]})
               for key in ("failed_pictures", "restored_pictures")]
    converter = Converter(outputs)
    native, audit = conversion.convert_with_repairs(converter, source, mode="both")
    assert len(converter.calls) == 2 and audit["picture_fallback"]["page"] == 6
    assert audit["picture_fallback"]["candidate_count"] == 0
    assert native["pictures"] == fixture["restored_pictures"]
    height = fixture["page_size"]["height"]
    for child in fixture["decision"]["children"]:
        box = child["bbox"]
        area = (box["r"] - box["l"]) * (box["b"] - box["t"])
        coverage = []
        for picture in native["pictures"]:
            for prov in picture["prov"]:
                b = prov["bbox"]
                top, bottom = (height - b["t"], height - b["b"]) if b["coord_origin"] == "BOTTOMLEFT" else (b["t"], b["b"])
                intersection = max(0, min(b["r"], box["r"]) - max(b["l"], box["l"])) * max(0, min(bottom, box["b"]) - max(top, box["t"]))
                coverage.append(intersection / area)
        assert max(coverage) >= .99
