"""NER evaluation on the gold TEST half (exact character-span match). Exit 1 below
the spec gate (span-F1 >= 0.80). Writes reports/m2_ner_eval.json.

python -m clincode_ml.evaluation.eval_ner data/annotation/gold.jsonl
"""
import json
import pathlib
import sys

from ..data.gold import read_jsonl, split_of
from .metrics import span_prf

GATE = 0.80


def evaluate(docs, predict) -> dict:
    gold, pred = [], []
    for d in docs:
        gold += [(d["document_id"], e["start"], e["end"], e["label"]) for e in d["entities"]]
        pred += [(d["document_id"], e["start"], e["end"], e["label"]) for e in predict(d["text"])]
    return span_prf(gold, pred)


def main(argv=None) -> int:
    from clincode_pipeline.stages.ner import NerStage

    argv = argv or sys.argv[1:]
    docs = [d for d in read_jsonl(argv[0]) if split_of(d["document_id"]) == "test"]
    stage = NerStage()
    res = evaluate(docs, stage.predict)
    res["provenance"] = stage.provenance
    out = pathlib.Path("reports/m2_ner_eval.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    f1 = res["overall"]["f1"]
    print(f"NER span-F1 on {len(docs)} test docs: {f1:.4f} (gate {GATE})")
    for lab, m in res["per_label"].items():
        print(
            f"  {lab:<11} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
            f"n={m['support']}"
        )
    return 0 if f1 >= GATE else 1


if __name__ == "__main__":
    sys.exit(main())