"""隔离比较的表格坐标与单题模型评分不能掩盖数据丢失。"""
import json

from experiments.pdf_ingestion.backend_compare_answers import grade, question_prompt
from experiments.pdf_ingestion.backend_compare_audit import TableReader, compare_matrix
from experiments.pdf_ingestion.backend_compare_report import readable_tables
from experiments.pdf_ingestion.semantic_report import visible_cells


def test_html_rowspan_keeps_issuer_in_correct_rows():
    reader = TableReader()
    reader.feed('<table><tr><th>主体</th><th>期间</th><th>利润</th></tr>'
                '<tr><td rowspan="2">A</td><td>2024</td><td>10</td></tr>'
                '<tr><td>2025</td><td>12</td></tr></table>')
    assert reader.tables == [[['主体', '期间', '利润'], ['A', '2024', '10'], ['A', '2025', '12']]]


def test_html_colspan_keeps_columns_aligned():
    reader = TableReader()
    reader.feed('<table><tr><th>主体</th><th colspan="2">经营数据</th></tr>'
                '<tr><td>A</td><td>10</td><td>12</td></tr></table>')
    assert reader.tables[0][0] == ['主体', '经营数据', '经营数据']
    assert reader.tables[0][1] == ['A', '10', '12']


def test_html_caption_is_not_inserted_into_numeric_cells():
    reader = TableReader()
    reader.feed('<table><caption>亿元</caption><tr><td>A&amp;B</td><td>12</td></tr></table>')
    assert reader.tables == [[['A&B', '12']]]


def test_same_numbers_under_wrong_headers_fail_coordinate_audit():
    result = compare_matrix([['主体', '利润', '收入'], ['A', '12', '10']],
                            [['主体', '收入', '利润'], ['A', '10', '12']])
    assert result['matched_cells'] == 2
    assert len(result['failures']) == 4


def test_missing_last_issuer_is_not_complete_table():
    result = compare_matrix([['主体', '利润'], ['A', '10']],
                            [['主体', '利润'], ['A', '10'], ['B', '12']])
    assert result['expected_cells'] == 6
    assert result['matched_cells'] == 4
    assert len(result['failures']) == 2


def test_extra_rows_are_reported_even_if_expected_cells_match():
    result = compare_matrix([['主体'], ['A'], ['伪造主体']], [['主体'], ['A']])
    assert result['extra_rows'] == 1


def test_numeric_format_is_not_a_relation_error():
    result = compare_matrix([['A', '1,234.50']], [['A', '1234.5']])
    assert result['matched_cells'] == 2


def test_primary_model_prompt_contains_only_its_question_and_evidence():
    case = {'id': 'one', 'question': '只回答这一题', 'fields': {'profit': 'number'}}
    task = json.loads(question_prompt(case, '仅第一题材料'))['tasks']
    assert len(task) == 1
    assert task[0] == {**case, 'material': '仅第一题材料'}


def test_public_rounding_addendum_does_not_change_original_gold():
    case = {'id': 'credit_s15', 'category': 'ratio', 'tolerance': 0.0006, 'needs_context': False,
            'expected': {'status': 'sufficient', 'values': {'ratio': 54.8657}}}
    answer = {'id': 'credit_s15', 'status': 'sufficient', 'values': {'ratio': 54.87}}
    result = grade(answer, case, '')
    assert result['task_correct']
    assert not result['original_tolerance_task_correct']
    assert case['tolerance'] == 0.0006
    answer['values']['ratio'] = 0.5487
    assert not grade(answer, case, '')['task_correct']


def test_display_normalization_keeps_full_table_coordinates():
    matrix = [['主体', '利润', '现金流'], ['A', '12', '7']]
    html = '<table><tr><th>主体</th><th>利润</th><th>现金流</th></tr><tr><td>A</td><td>12</td><td>7</td></tr></table>'
    compact = '表头 | 主体 | 利润 | 现金流\n行1 | A | 12 | 7'
    assert visible_cells(readable_tables(html), matrix) == {(1, 0), (1, 1), (1, 2)}
    assert visible_cells(readable_tables(compact), matrix) == {(1, 0), (1, 1), (1, 2)}


def test_display_normalization_cannot_recover_a_truncated_last_field():
    matrix = [['主体', '利润', '现金流'], ['A', '12', '7']]
    compact = '表头 | 主体 | 利润 | 现金流\n行1 | A | 12'
    assert (1, 2) not in visible_cells(readable_tables(compact), matrix)
