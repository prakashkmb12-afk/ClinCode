"""DVC stage: evaluate hybrid retrieval + ONNX cross-encoder + coding rules on the
untouched TEST half of gold_codes.jsonl and enforce the M3 recall gates.

python -m clincode_ml.evaluation.eval_retrieval --gold data/annotation/gold_codes.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import defaultdict

import yaml

from ..retrieval.fusion import evaluate
from ..retrieval.hierarchy import Hierarchy, normalise
from ..retrieval.reranker import OnnxReranker, sigmoid
from ..retrieval.retriever import HybridRetriever
from ..retrieval.rules import apply_all
from .gold_pairs import read, validate

GATE_RECALL_5 = 0.85
GATE_RECALL_20 = 0.90


def split_of(document_id: str) -> str:
    return (
        "val"
        if int(hashlib.sha1(str(document_id).encode()).hexdigest(), 16) % 2 == 0
        else "test"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/annotation/gold_codes.jsonl")
    ap.add_argument("--codes", default="data/processed/icd10_codes.jsonl")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--out-json", default="reports/m3_retrieval.json")
    ap.add_argument("--out-md", default="reports/m3_retrieval.md")
    a = ap.parse_args()

    params = yaml.safe_load(pathlib.Path(a.params).read_text(encoding="utf-8"))
    top_k = params["retrieval"]["top_k"]

    records = [
        json.loads(line)
        for line in pathlib.Path(a.codes).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hierarchy = Hierarchy.from_records(records)
    pairs = read(a.gold)
    problems = validate(pairs, hierarchy)
    if problems:
        for p in problems[:10]:
            print("PROBLEM:", p)
        return 1

    test_pairs = [p for p in pairs if split_of(p["document_id"]) == "test"]
    val_pairs = [p for p in pairs if split_of(p["document_id"]) == "val"]

    retriever = HybridRetriever()
    reranker = OnnxReranker()

    retrieval_eval = []
    final_eval = []
    by_letter: dict[str, list[tuple[list[str], list[str]]]] = defaultdict(list)

    for p in test_pairs:
        gold_code = normalise(p["code"])
        cands = retriever.retrieve(
            p["mention"],
            p.get("section"),
            p.get("normalized_text"),
            top_k=top_k,
        )
        retrieval_eval.append(([gold_code], [c["code"] for c in cands]))

        mention_ctx = f"{p.get('section', 'unknown')}: {p['mention']}"
        scores = sigmoid(reranker.score(mention_ctx, cands)) if cands else []
        scored = sorted(
            (
                {**c, "score": float(s), "cross_encoder": float(s)}
                for c, s in zip(cands, scores)
            ),
            key=lambda c: -c["score"],
        )
        kept, _ = apply_all(scored, hierarchy, p["mention"], p.get("section", ""))
        ranked_codes = [c["code"] for c in kept]
        final_eval.append(([gold_code], ranked_codes))
        by_letter[gold_code[:1]].append(([gold_code], ranked_codes))

    ret_metrics = evaluate(retrieval_eval)
    fin_metrics = evaluate(final_eval)
    per_letter = {k: evaluate(v) for k, v in sorted(by_letter.items())}

    emb_prov = json.loads(
        pathlib.Path("artifacts/embedder/onnx/provenance.json").read_text(encoding="utf-8")
    )
    rr_prov = json.loads(
        pathlib.Path("artifacts/reranker/onnx/provenance.json").read_text(encoding="utf-8")
    )

    r5_ok = fin_metrics["recall_at_5"] >= GATE_RECALL_5
    r20_ok = fin_metrics["recall_at_20"] >= GATE_RECALL_20
    passed = r5_ok and r20_ok

    report_data = {
        "status": "PASS" if passed else "FAIL",
        "splits": {"val_pairs": len(val_pairs), "test_pairs": len(test_pairs)},
        "gates": {
            "recall_at_5": {
                "value": round(fin_metrics["recall_at_5"], 4),
                "threshold": GATE_RECALL_5,
                "pass": r5_ok,
            },
            "recall_at_20": {
                "value": round(fin_metrics["recall_at_20"], 4),
                "threshold": GATE_RECALL_20,
                "pass": r20_ok,
            },
        },
        "retrieval_only": ret_metrics,
        "reranked_and_rules": fin_metrics,
        "per_letter": per_letter,
        "onnx_parity": {
            "embedder_max_abs": emb_prov["onnx_parity_max_abs"],
            "reranker_max_abs": rr_prov["onnx_parity_max_abs"],
        },
    }

    out_json = pathlib.Path(a.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    lines = [
        "# Milestone 3 Retrieval & Reranking Evaluation",
        "",
        f"- **Status:** `{report_data['status']}`",
        f"- **Held-out Test Pairs:** {len(test_pairs)} (Val pairs used for reranker training: {len(val_pairs)})",
        f"- **Recall@5:** `{fin_metrics['recall_at_5']:.4f}` (Gate `>= {GATE_RECALL_5:.2f}`)",
        f"- **Recall@20:** `{fin_metrics['recall_at_20']:.4f}` (Gate `>= {GATE_RECALL_20:.2f}`)",
        f"- **Recall@1 / MRR:** `{fin_metrics['recall_at_1']:.4f}` / `{fin_metrics['mrr']:.4f}`",
        f"- **Embedder ONNX Parity:** `{emb_prov['onnx_parity_max_abs']:.2e}`",
        f"- **Reranker ONNX Parity:** `{rr_prov['onnx_parity_max_abs']:.2e}`",
        "",
        "## Per-Chapter Breakdown (Test Split)",
        "",
        "| Chapter | N | Recall@1 | Recall@5 | Recall@20 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for letter, m in per_letter.items():
        lines.append(
            f"| {letter} | {m['n']} | {m['recall_at_1']:.3f} | "
            f"{m['recall_at_5']:.3f} | {m['recall_at_20']:.3f} | {m['mrr']:.3f} |"
        )
    pathlib.Path(a.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"M3 Eval [{report_data['status']}]: "
        f"recall@1={fin_metrics['recall_at_1']:.4f}, "
        f"recall@5={fin_metrics['recall_at_5']:.4f} (gate>={GATE_RECALL_5}), "
        f"recall@20={fin_metrics['recall_at_20']:.4f} (gate>={GATE_RECALL_20}), "
        f"mrr={fin_metrics['mrr']:.4f}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())