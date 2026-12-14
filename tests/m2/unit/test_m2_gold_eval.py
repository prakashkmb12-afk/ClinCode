"""Gold-set validation, deterministic split, Label Studio conversion and the metrics."""
import pytest

from clincode_ml.data.gold import report, split_of, validate
from clincode_ml.data.label_studio import convert
from clincode_ml.evaluation.metrics import assertion_scores, span_prf

DOC = {
    "document_id": "d1",
    "text": "Denies chest pain.",
    "entities": [{"start": 7, "end": 17, "label": "condition", "assertion": "absent"}],
}


def test_validate_catches_bad_rows():
    bad = {
        "document_id": "d2",
        "text": "abc def",
        "entities": [
            {"start": 0, "end": 4, "label": "condition", "assertion": "present"},  # trailing space
            {"start": 2, "end": 7, "label": "drug", "assertion": "maybe"},          # overlap + labels
        ],
    }
    errs = validate([DOC, bad])
    assert any("whitespace" in e for e in errs) and any("overlaps" in e for e in errs)
    assert any("bad label" in e for e in errs) and any("bad assertion" in e for e in errs)
    assert validate([DOC]) == []


def test_split_is_deterministic_and_train_overlap_flagged():
    assert split_of("d1") == split_of("d1") and split_of("d1") in {"val", "test"}
    _, problems = report([DOC], [DOC])
    assert any("BOTH gold and train" in p for p in problems)
    assert any("< 30" in p for p in problems)  # too few examples per class


def test_label_studio_conversion():
    task = {
        "data": {"text": DOC["text"], "document_id": "d1"},
        "annotations": [
            {
                "result": [
                    {
                        "id": "r1",
                        "type": "labels",
                        "from_name": "label",
                        "value": {"start": 7, "end": 17, "labels": ["condition"]},
                    },
                    {
                        "id": "r1",
                        "type": "choices",
                        "from_name": "assertion",
                        "value": {"choices": ["absent"]},
                    },
                ]
            }
        ],
    }
    assert convert([task]) == [DOC]
    task["annotations"][0]["result"].pop()
    with pytest.raises(ValueError):
        convert([task])


def test_span_prf_and_assertion_scores():
    gold = [("d", 0, 5, "condition"), ("d", 7, 9, "medication")]
    pred = [("d", 0, 5, "condition"), ("d", 7, 10, "medication")]
    m = span_prf(gold, pred)
    assert m["overall"]["f1"] == pytest.approx(0.5)
    assert m["per_label"]["condition"]["f1"] == 1.0
    s = assertion_scores(["present", "absent", "absent"], ["present", "absent", "present"])
    assert s["per_class"]["absent"] == pytest.approx(2 / 3)
    assert s["labels"] == ["absent", "present"]