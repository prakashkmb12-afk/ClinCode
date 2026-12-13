"""M2 definition-of-done checks. Exit 0 means ready to tag v0.2.0-M2.

Needs: trained exported models in artifacts/, the gold set, DATABASE_URL exported,
and at least one chart processed with `run_chart`.
"""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = [
    "ml/src/clincode_ml/labels.py",
    "ml/src/clincode_ml/data/gold.py",
    "ml/src/clincode_ml/data/label_studio.py",
    "ml/src/clincode_ml/ner/dataset.py",
    "ml/src/clincode_ml/ner/train_ner.py",
    "ml/src/clincode_ml/ner/export_onnx.py",
    "ml/src/clincode_ml/assertion/context.py",
    "ml/src/clincode_ml/assertion/augment.py",
    "ml/src/clincode_ml/assertion/train_assertion.py",
    "ml/src/clincode_ml/evaluation/metrics.py",
    "ml/src/clincode_ml/evaluation/eval_ner.py",
    "ml/src/clincode_ml/evaluation/eval_assertion.py",
    "services/pipeline/src/clincode_pipeline/config.py",
    "services/pipeline/src/clincode_pipeline/stages/onnx_model.py",
    "services/pipeline/src/clincode_pipeline/stages/ner.py",
    "services/pipeline/src/clincode_pipeline/stages/assertion.py",
    "services/pipeline/src/clincode_pipeline/stages/normalize.py",
    "services/pipeline/src/clincode_pipeline/resources/abbreviations.yaml",
    "services/pipeline/src/clincode_pipeline/resources/concepts.csv",
    "services/pipeline/src/clincode_pipeline/provenance.py",
    "services/pipeline/src/clincode_pipeline/run_chart.py",
    "db/migrations/versions/m2_0001_entities_normalized.py",
    "docs/annotation_guidelines.md",
    "docs/adr/0003-m2-clinical-nlp.md",
    "data/annotation/gold.jsonl",
    "data/annotation/train.jsonl",
    "artifacts/ner/onnx/model.onnx",
    "artifacts/assertion/onnx/model.onnx",
]

results = []


def ok(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'OK' if cond else 'XX'}] {name} {detail}")


def run(args):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(["ml/src", "services/pipeline/src", "."]),
    }
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env).returncode


for f in FILES:
    ok(f"file {f}", (ROOT / f).exists())

gold_exists = (ROOT / "data/annotation/gold.jsonl").exists()
ok(
    "gold set valid, >= 30 per assertion, no train overlap",
    gold_exists
    and run(
        [
            "-m",
            "clincode_ml.data.gold",
            "data/annotation/gold.jsonl",
            "data/annotation/train.jsonl",
        ]
    )
    == 0,
)
ok("unit tests", run(["-m", "pytest", "-q", "tests/m2/unit"]) == 0)

for name in ("ner", "assertion"):
    prov = ROOT / f"artifacts/{name}/onnx/provenance.json"
    p = json.loads(prov.read_text(encoding="utf-8")) if prov.exists() else {}
    ok(
        f"{name} ONNX parity recorded <= 1e-4",
        p.get("onnx_parity_max_abs", 1) <= 1e-4,
        f"({p.get('onnx_parity_max_abs')})",
    )

ok(
    "NER span-F1 >= 0.80 on gold test",
    gold_exists
    and run(["-m", "clincode_ml.evaluation.eval_ner", "data/annotation/gold.jsonl"]) == 0,
)
ok(
    "assertion macro-F1 and absent-F1 >= 0.90 on gold test",
    gold_exists
    and run(["-m", "clincode_ml.evaluation.eval_assertion", "data/annotation/gold.jsonl"])
    == 0,
)

if not os.getenv("DATABASE_URL"):
    ok("DATABASE_URL exported", False)
else:
    ok("integration tests", run(["-m", "pytest", "-q", "tests/m2/integration"]) == 0)
    import sqlalchemy as sa

    eng = sa.create_engine(os.environ["DATABASE_URL"])
    with eng.connect() as c:
        n = c.execute(
            sa.text("SELECT count(*) FROM entities WHERE normalized_text IS NOT NULL")
        ).scalar()
        bad = c.execute(
            sa.text(
                "SELECT count(*) FROM entities e JOIN documents d "
                "ON d.id = e.document_id WHERE substr(d.deid_text, "
                "e.start_char + 1, e.end_char - e.start_char) <> e.text"
            )
        ).scalar()
        prov_count = c.execute(
            sa.text("SELECT count(*) FROM pipeline_runs WHERE stage = 'ner'")
        ).scalar()
    ok("entities written by run_chart", n > 0, f"({n})")
    ok("every stored span equals deid_text[start:end]", bad == 0, f"({bad} bad)")
    ok("provenance rows in pipeline_runs", prov_count > 0)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)