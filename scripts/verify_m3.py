"""End-to-end Milestone 3 verification gate script."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import sqlalchemy as sa
from qdrant_client import QdrantClient

from clincode_ml.evaluation.gold_pairs import read as read_gold, validate as validate_gold
from clincode_ml.retrieval.embedder import OnnxEmbedder
from clincode_ml.retrieval.hierarchy import Hierarchy
from clincode_ml.retrieval.reranker import OnnxReranker, sigmoid

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" -- {detail}" if detail else ""))


def main() -> int:
    required_files = [
        "ml/src/clincode_ml/retrieval/hierarchy.py",
        "ml/src/clincode_ml/data/prepare_icd10.py",
        "ml/src/clincode_ml/retrieval/sparse.py",
        "ml/src/clincode_ml/retrieval/fusion.py",
        "ml/src/clincode_ml/retrieval/embedder.py",
        "ml/src/clincode_ml/retrieval/build_index.py",
        "ml/src/clincode_ml/evaluation/gold_pairs.py",
        "ml/src/clincode_ml/retrieval/query.py",
        "ml/src/clincode_ml/retrieval/retriever.py",
        "ml/src/clincode_ml/retrieval/hard_negatives.py",
        "ml/src/clincode_ml/retrieval/reranker.py",
        "ml/src/clincode_ml/retrieval/rules.py",
        "ml/src/clincode_ml/retrieval/train_reranker.py",
        "ml/src/clincode_ml/evaluation/eval_retrieval.py",
        "services/pipeline/src/clincode_pipeline/stages/retrieve.py",
        "services/pipeline/src/clincode_pipeline/stages/rank.py",
        "services/pipeline/src/clincode_pipeline/suggest_chart.py",
        "db/migrations/versions/m3_0001_code_suggestions.py",
        "docs/coding_rules.md",
        "docs/adr/0006-icd10-hybrid-retrieval-and-coding-rules.md",
        "docker-compose.m3.yml",
        "dvc.yaml",
    ]
    missing = [f for f in required_files if not pathlib.Path(f).exists()]
    check("Required M3 source, migration, and docs files exist", not missing, f"missing={missing}")

    codes_path = pathlib.Path("data/processed/icd10_codes.jsonl")
    records = [json.loads(l) for l in codes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    h = Hierarchy.from_records(records)
    check(
        "ICD-10-CM master table parsed (>= 70,000 codes) & DVC-tracked",
        len(records) >= 70000 and pathlib.Path("data/processed/icd10_codes.jsonl.dvc").exists(),
        f"codes={len(records)}",
    )

    gold_pairs = read_gold("data/annotation/gold_codes.jsonl")
    gold_problems = validate_gold(gold_pairs, h)
    check(
        "Gold mention-to-code dataset valid & DVC-tracked",
        not gold_problems and pathlib.Path("data/annotation/gold_codes.jsonl.dvc").exists(),
        f"pairs={len(gold_pairs)}, problems={len(gold_problems)}",
    )

    emb_prov = json.loads(pathlib.Path("artifacts/embedder/onnx/provenance.json").read_text(encoding="utf-8"))
    emb = OnnxEmbedder()
    vec = emb.encode("acute on chronic systolic heart failure")
    check(
        "ONNX query embedder parity <= 1e-4 and 384-d unit output",
        emb_prov["onnx_parity_max_abs"] <= 1e-4 and vec.shape == (384,) and abs(np.linalg.norm(vec) - 1.0) < 1e-5,
        f"diff={emb_prov['onnx_parity_max_abs']:.2e}",
    )

    rr_prov = json.loads(pathlib.Path("artifacts/reranker/onnx/provenance.json").read_text(encoding="utf-8"))
    rr = OnnxReranker()
    scores = sigmoid(rr.score("assessment: heart failure", [{"text": "Heart failure, unspecified"}]))
    check(
        "ONNX cross-encoder reranker parity <= 1e-4 and CPU inference",
        rr_prov["onnx_parity_max_abs"] <= 1e-4 and len(scores) == 1,
        f"diff={rr_prov['onnx_parity_max_abs']:.2e}",
    )

    qc = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=30)
    q_count = qc.count("icd10").count
    check("Qdrant 'icd10' collection matches processed code count", q_count == len(records), f"qdrant={q_count}")

    rep = json.loads(pathlib.Path("reports/m3_retrieval.json").read_text(encoding="utf-8"))
    r5 = rep["reranked_and_rules"]["recall_at_5"]
    r20 = rep["reranked_and_rules"]["recall_at_20"]
    check(
        "Held-out test Recall@5 >= 0.85 and Recall@20 >= 0.90",
        r5 >= 0.85 and r20 >= 0.90 and rep["status"] == "PASS",
        f"recall@5={r5:.4f}, recall@20={r20:.4f}",
    )

    forbidden = ("import torch", "from torch", "sentence_transformers")
    offenders = []
    for py in pathlib.Path("services/pipeline").rglob("*.py"):
        body = py.read_text(encoding="utf-8")
        if any(tok in body for tok in forbidden):
            offenders.append(str(py))
    check("Pipeline service stays PyTorch-free", not offenders, f"offenders={offenders}")

    db_url = os.environ["DATABASE_URL"]
    eng = sa.create_engine(db_url)
    with eng.connect() as conn:
        alembic_ver = conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar()
        null_check = conn.execute(
            sa.text(
                "SELECT COUNT(*) FROM code_suggestions "
                "WHERE band IS NOT NULL OR calibrated_conf IS NOT NULL"
            )
        ).scalar()
        sug_count = conn.execute(sa.text("SELECT COUNT(*) FROM code_suggestions")).scalar()
    check(
        "Database at m3_0001 with M4 calibration columns left NULL",
        alembic_ver == "m3_0001" and sug_count >= 1 and null_check == 0,
        f"alembic={alembic_ver}, suggestions={sug_count}, non_null_m4={null_check}",
    )

    env = dict(os.environ, PYTHONPATH="ml/src;services/pipeline/src;.")
    u_rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/m3/unit"], env=env).returncode
    check("M3 unit test suite passes", u_rc == 0)

    i_rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/m3/integration"], env=env).returncode
    check("M3 integration test suite passes", i_rc == 0)

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"\nMilestone 3 Verification Summary: {passed}/{len(CHECKS)} checks passed.")
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())