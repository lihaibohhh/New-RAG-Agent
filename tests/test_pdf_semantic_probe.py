"""检查模型评测不会把错配、缺字段和不完整名单计为正确。"""
from copy import deepcopy

import pytest

from experiments.pdf_ingestion.semantic_models import parse_json, score_answer
from experiments.pdf_ingestion.semantic_report import equivalent_cell, visible_cells


def case(values, *, status="sufficient", needs_context=False):
    return {"id":"sample","category":"semantic","expected":{"status":status,"values":values},
            "tolerance":0.0006,"needs_context":needs_context}


def answer(values, *, status="sufficient"):
    return {"id":"sample","status":status,"values":values,"explanation":"依据原表核对。","evidence":["p40"]}


def test_equal_values_do_not_allow_wrong_subject():
    gold=case({"issuer":"华润电力投资有限公司","ratio":1.08})
    assert not score_answer(answer({"issuer":"深圳能源集团股份有限公司","ratio":1.08}),gold,"")["task_correct"]


def test_swapped_cashflow_and_profit_fail():
    gold=case({"profit":25.85,"cashflow":2.72})
    assert not score_answer(answer({"profit":2.72,"cashflow":25.85}),gold,"")["task_correct"]


@pytest.mark.parametrize("values", [{"issuers":["A"]},{"issuers":["A","A"]},{"issuers":["A","B","C"]}])
def test_exhaustive_list_does_not_accept_partial_or_duplicate(values):
    assert not score_answer(answer(values),case({"issuers":["A","B"]}),"")["task_correct"]


def test_ranked_values_must_keep_order():
    gold=case({"profits_ordered":[82.93,81.58,80.32]})
    assert not score_answer(answer({"profits_ordered":[80.32,81.58,82.93]}),gold,"")["task_correct"]


def test_missing_null_field_is_not_valid_abstention():
    gold=case({"growth":None},status="insufficient")
    assert not score_answer(answer({},status="insufficient"),gold,"")["task_correct"]
    assert score_answer(answer({"growth":None},status="insufficient"),gold,"")["task_correct"]


def test_boolean_is_not_a_numeric_result():
    assert not score_answer(answer({"value":True}),case({"value":1}),"")["task_correct"]


def test_rounding_tolerance_does_not_accept_wrong_scale():
    gold=case({"margin":23.307})
    assert score_answer(answer({"margin":23.3071}),gold,"")["task_correct"]
    assert not score_answer(answer({"margin":0.23307}),gold,"")["task_correct"]


def test_missing_period_abstention_differs_from_task_completion():
    gold=case({"year":2025},needs_context=True)
    result=score_answer(answer({"year":None},status="insufficient"),gold,"第40页数字，无期间。")
    assert result["correct_missing_context_abstention"]
    assert not result["task_correct"]
    assert not result["context_present"]


def test_scoring_does_not_mutate_frozen_gold():
    gold=case({"ratio":0.71})
    before=deepcopy(gold)
    score_answer(answer({"ratio":0.71}),gold,"")
    assert gold==before


def test_only_json_is_decoded():
    assert parse_json('```json\n{"answers": []}\n```')=={"answers":[]}
    with pytest.raises(ValueError):
        parse_json("答案正确，所以通过")


@pytest.mark.parametrize("actual,expected", [(1262.6,"1,262.60"),(1.0,"1.00"),("AAA/ 稳定","AAA/稳定")])
def test_transcription_format_changes_preserve_cell_value(actual,expected):
    assert equivalent_cell(actual,expected)


@pytest.mark.parametrize("actual,expected", [(0.71,"71"),("华润电力","深圳能源"),(None,"0"),(True,"1")])
def test_transcription_never_accepts_scale_subject_or_missing_value_changes(actual,expected):
    assert not equivalent_cell(actual,expected)


def test_same_number_on_another_subject_cannot_supply_missing_row():
    matrix=[["发行人中文名称","流动比率"],["A","1.08"],["B","1.08"]]
    found=visible_cells("[p40:r1] 发行人中文名称=A；流动比率=1.08",matrix)
    assert (1,1) in found
    assert (2,1) not in found


def test_truncated_value_cannot_pass_evidence_coverage():
    matrix=[["发行人中文名称","流动比率"],["A","1.08"]]
    assert (1,1) not in visible_cells("发行人中文名称=A；流动比率=1.0...",matrix)


def test_markdown_requires_correct_column_position():
    matrix=[["发行人中文名称","净利润","经营活动现金净流量"],["A","25.85","2.72"]]
    found=visible_cells("| A | 2.72 | 25.85 |",matrix)
    assert (1,1) not in found
    assert (1,2) not in found


def test_subject_prefix_cannot_be_confused_with_exact_subject():
    matrix=[["发行人中文名称","流动比率"],["A","1.08"],["AB","1.08"]]
    found=visible_cells("[p40:r2] 发行人中文名称=AB；流动比率=1.08",matrix)
    assert (1,1) not in found
    assert (2,1) in found
