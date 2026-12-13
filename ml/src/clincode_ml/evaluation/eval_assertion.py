"""Assertion evaluation on the gold TEST half using GOLD spans (so NER errors do not leak
in). Gates: macro F1 >= 0.90 and absent-class F1 >= 0.90. Writes reports/m2_assertion_eval.json.

python -m clincode_ml.evaluation.eval_assertion data/annotation/gold.jsonl
"""
import json
import pathlib
import sys

from ..data.gold import read_jsonl, split_of
from .metrics import assertion_scores

GATE_MACRO, GATE_ABSENT = 0.90, 0.90


def evaluate(docs, predict) -> dict:
    y_true, y_pred = [], []
    for d in docs:
        ents = [{**e, "section": e.get("section")} for e in d["entities"]]
        if not ents:
            continue
        y_true += [e["assertion"] for e in ents]
        y_pred += [e["assertion"] for e in predict(d["text"], ents)]
    return assertion_scores(y_true, y_pred)


def main(argv=None) -> int:
    from clincode_pipeline.stages.assertion import AssertionStage

    argv = argv or sys.argv[1:]
    docs = [d for d in read_jsonl(argv[0]) if split_of(d["document_id"]) == "test"]
    stage = AssertionStage()
    res = evaluate(docs, stage.predict)
    res["provenance"] = stage.provenance
    out = pathlib.Path("reports/m2_assertion_eval.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    absent = res["per_class"].get("absent", 0.0)
    print(
        f"assertion macro-F1 {res['macro_f1']:.4f} (gate {GATE_MACRO}), "
        f"absent F1 {absent:.4f} (gate {GATE_ABSENT})"
    )
    for lab, v in res["per_class"].items():
        print(f"  {lab:<12} F1={v:.3f} n={res['support'][lab]}")
    return 0 if res["macro_f1"] >= GATE_MACRO and absent >= GATE_ABSENT else 1


if __name__ == "__main__":
    sys.exit(main())