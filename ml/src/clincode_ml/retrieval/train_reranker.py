"""DVC stage: mine hard negatives, fine-tune the cross-encoder, export to ONNX.

python -m clincode_ml.retrieval.train_reranker --gold data/annotation/gold_codes.jsonl

Trains on the gold VAL half only. The TEST half is never seen here - it is what
eval_retrieval.py reports the gate on, and a reranker tuned on it would make
recall@5 a number about the reranker rather than about the system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import mlflow
import yaml

from ..evaluation.gold_pairs import read, validate
from .hard_negatives import build_pairs
from .hierarchy import Hierarchy
from .reranker import export_onnx, train
from .retriever import HybridRetriever

OUT = pathlib.Path("artifacts/reranker")


def split_of(document_id: str) -> str:
    """Identical to M2's gold split so a chart never changes halves."""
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
    ap.add_argument("--no-retrieved-negatives", action="store_true")
    a = ap.parse_args()

    if not os.getenv("MLFLOW_TRACKING_URI"):
        mlruns_dir = pathlib.Path("mlruns").resolve()
        mlruns_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}")

    params = yaml.safe_load(pathlib.Path(a.params).read_text(encoding="utf-8"))["reranker"]
    records = [
        json.loads(line)
        for line in pathlib.Path(a.codes).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hierarchy = Hierarchy.from_records(records)
    pairs = read(a.gold)
    problems = validate(pairs, hierarchy)
    if problems:
        print("gold set is not usable for training:")
        for p in problems[:10]:
            print("  PROBLEM:", p)
        return 1

    train_pairs = [p for p in pairs if split_of(p["document_id"]) == "val"]
    retrieved = {}
    if not a.no_retrieved_negatives:
        # The hardest negatives are the ones the live retriever actually returns.
        retriever = HybridRetriever()
        for p in train_pairs:
            retrieved[p["mention"]] = [
                c["code"]
                for c in retriever.retrieve(
                    p["mention"],
                    p.get("section"),
                    p.get("normalized_text"),
                    top_k=params["negatives_from_retriever"],
                )
            ]

    rows = build_pairs(train_pairs, hierarchy, retrieved, seed=params["seed"])
    positives = sum(r["label"] for r in rows)
    print(
        f"{len(rows)} training rows ({positives} positive, "
        f"{len(rows) - positives} hard negatives) from {len(train_pairs)} gold pairs"
    )

    mlflow.set_experiment("clincode-m3-reranker")
    with mlflow.start_run(run_name="icd10-cross-encoder") as run:
        mlflow.log_params(
            {
                **params,
                "gold_pairs": len(train_pairs),
                "rows": len(rows),
                "positives": positives,
            }
        )
        train(
            rows,
            str(OUT / "model"),
            params["epochs"],
            params["batch"],
            params["lr"],
            params["seed"],
        )
        parity = export_onnx(
            str(OUT / "model"),
            str(OUT / "onnx"),
            samples=[
                (
                    f"{p.get('section', 'unknown')}: {p['mention']}",
                    hierarchy.get(p["code"])["description"],
                )
                for p in train_pairs[:20]
            ],
        )
        mlflow.log_metric("reranker_onnx_parity_max_abs", parity)
        mlflow.log_artifacts(str(OUT / "onnx"), artifact_path="reranker")
        mlflow.set_tag("run_id", run.info.run_id)

    return 0 if parity <= 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())