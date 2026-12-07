import pytest

from experiments.pdf_ingestion.blind_metrics import apply_gold_corrections, tuple_visibility, visible


def case():
    return {"id":"example","kind":"table","subject":"新能源","metric":"10万元以下",
            "value":"1380791","period":"2026年1-6月","unit":"辆","scope_terms":["本月累计"]}


def test_numeric_support_rejects_embedded_and_fractional_numbers():
    item={**case(),"metric":"PE","value":"16"}
    assert not visible("PE\n新能源=1616",item)
    assert not visible("PE\n新能源=0.16",item)
    assert visible("PE\n新能源=16",item)


def test_price_header_alias_and_comma_normalization_preserve_unit():
    text="2026年1-6月 单位：辆 本月累计\n新能源；10万以下=1,380,791"
    assert tuple_visibility(text,case())["tuple_tokens_visible"]
    assert not tuple_visibility(text.replace("辆","万辆"),case())["unit_visible"]
    assert not tuple_visibility(text.replace("辆","万辆"),{**case(),"unit":"亿元"})["unit_visible"]


def test_value_visibility_does_not_imply_correct_period_and_group():
    text="2025年1-6月 单位：辆 同期累计\n新能源；10万以下=1,380,791"
    result=tuple_visibility(text,case())
    assert result["value_visible"]
    assert not result["period_visible"]
    assert not result["scope_visible"]
    assert not result["tuple_tokens_visible"]


def test_explicit_errata_cannot_change_query_and_preserves_original():
    original={"cases":[{**case(),"question":"Frozen query","required_terms":["新能源","1380791"]}]}
    correction={"id":"example","old_value":"1380791","new_value":"1380792","primary_question_text_change":False}
    result=apply_gold_corrections(original,{"corrections":[correction]})
    assert result["cases"][0]["question"]=="Frozen query"
    assert original["cases"][0]["value"]=="1380791"
    with pytest.raises(ValueError,match="另行检索"):
        apply_gold_corrections(original,{"corrections":[{**correction,"primary_question_text_change":True}]})


def test_source_row_check_rejects_value_from_another_financial_metric():
    from experiments.pdf_ingestion.blind_source_review import row_alignment

    words=[[0,0,10,10,"经营活动现金流"],[20,0,30,10,"735"],
           [0,30,10,40,"筹资活动现金流"],[20,30,30,40,"-1,145"]]
    assert row_alignment(words,"经营活动现金流","-1145")["state"]=="different_rows"
    assert row_alignment(words,"经营活动现金流","735")["state"]=="row_aligned"
    assert row_alignment(words,"经营活动现金流","736")["state"]=="native_subject_or_value_missing"
