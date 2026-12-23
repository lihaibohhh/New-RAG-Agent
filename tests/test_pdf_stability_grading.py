"""阻止关键字复述、数值子串或非法引用造成验收分数虚高。"""

from argparse import Namespace
import json

import pytest

from tests.manual.docling_validation import stability_eval


@pytest.mark.parametrize(
    "answer,expected",
    [
        ({"answer": "90.0万吨", "uncertain": False, "citations": ["c"]}, True),
        ({"answer": "190万吨", "uncertain": False, "citations": ["c"]}, False),
        (
            {"answer": "无法确认是否90万吨", "uncertain": True, "citations": ["c"]},
            False,
        ),
        ({"answer": "90万吨", "uncertain": False, "citations": ["invented"]}, False),
        ({"answer": None, "uncertain": False, "citations": ["c"]}, False),
        (["not-an-object"], False),
    ],
)
def test_grading_requires_numeric_equivalence_complete_answer_and_actual_citation(
    tmp_path, monkeypatch, answer, expected
):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()

    def save(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    save(
        fixtures / "pdf_stability_questions.json",
        {"cases": [{"id": "q", "sample": "report", "terms": [["90"], ["万吨"]]}]},
    )
    for kind in ("tables", "figures"):
        save(fixtures / f"pdf_stability_{kind}.json", {"cases": []})
    monkeypatch.setattr(stability_eval, "FIXTURES", fixtures)
    save(
        tmp_path / "manifest.json",
        {"samples": [{"id": "report", "source_file": "report.pdf"}]},
    )
    output = tmp_path / "runs" / "check"
    output.mkdir(parents=True)
    save(
        output / "retrieval.json",
        [
            {
                "arm": "enhanced",
                "id": "q",
                "evidence": [
                    {"chunk_id": "c", "source_file": "report.pdf", "source_pages": [1]}
                ],
            }
        ],
    )
    save(
        output / "answers.json",
        [
            {
                "arm": "enhanced",
                "id": "q",
                "response": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(answer, ensure_ascii=False)
                            },
                        }
                    ]
                },
            }
        ],
    )
    stability_eval.grade(Namespace(root=tmp_path, label="check", baseline_label=None))
    result = json.loads((output / "grading.json").read_text(encoding="utf-8"))
    assert result["cases"][0]["field_and_reference_pass"] is expected
