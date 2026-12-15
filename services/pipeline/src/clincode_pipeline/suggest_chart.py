"""Run M3's retrieval and ranking over a chart's stored entities and write
code_suggestions.

    python -m clincode_pipeline.suggest_chart <document_id> [<document_id> ...]

Picks up where M2's run_chart left off: entities are already in the database with
their assertion, section, offsets and normalized_text. This CLI adds the retrieve
and rank stages and is idempotent - re-running replaces a chart's suggestions.
M4 wraps exactly these two stages into the queue worker with per-stage
checkpoints; the stage classes do not change.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import uuid
from datetime import datetime, timezone

from clincode_ml.labels import CODEABLE
from clincode_ml.retrieval.hierarchy import Hierarchy
from sqlalchemy import create_engine, text

from . import config
from .provenance import stamp
from .stages.rank import RankStage
from .stages.retrieve import RetrieveStage

STAGES = ("retrieve", "rank")

SELECT_ENTITIES = text("""
    SELECT id, text, label, start_char, end_char, section, assertion, normalized_text
    FROM entities WHERE document_id = :d ORDER BY start_char""")

INSERT_SUGGESTION = text("""
    INSERT INTO code_suggestions (id, document_id, entity_id, icd10_code, description,
        rank, raw_score, calibrated_conf, band, justification_md,
        grounded, evidence_spans, provenance)
    VALUES (:id, :document_id, :entity_id, :icd10_code, :description, :rank, :raw_score,
        NULL, NULL, NULL, NULL, :evidence_spans, :provenance)""")

INSERT_RUN = text("""
    INSERT INTO pipeline_runs (id, document_id, stage, status, model_versions,
        started_at, finished_at)
    VALUES (:id, :document_id, :stage, :status, :model_versions, :started_at, :finished_at)""")


def load_hierarchy(path: str = "data/processed/icd10_codes.jsonl") -> Hierarchy:
    records = [
        json.loads(line)
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return Hierarchy.from_records(records)


def codeable(entities: list[dict]) -> list[dict]:
    """FR-8, exactly as M2 defined it - imported, not reimplemented."""
    include_hist = getattr(config, "INCLUDE_HISTORICAL", False)
    keep = CODEABLE | ({"historical"} if include_hist else set())
    return [e for e in entities if e["assertion"] in keep]


def main(argv=None) -> int:
    ids = argv or sys.argv[1:]
    if not ids:
        print(__doc__)
        return 2
    engine = create_engine(config.DATABASE_URL)
    retrieve = RetrieveStage()
    rank = RankStage(load_hierarchy())
    status_ok = getattr(
        config, "RUN_STATUS_OK", os.getenv("PIPELINE_RUN_STATUS_OK", "succeeded")
    )

    for doc_id in ids:
        with engine.begin() as conn:
            rows = conn.execute(SELECT_ENTITIES, {"d": doc_id}).mappings().all()
            if not rows:
                print(f"{doc_id}: no entities - run M2's `make run-chart` first")
                continue
            entities = [dict(r) for r in rows]
            targets = codeable(entities)

            t0 = datetime.now(timezone.utc)
            cands = retrieve.candidates(targets)
            prov = {"retrieve": stamp("retrieve", retrieve.provenance, t0)}

            t1 = datetime.now(timezone.utc)
            suggestions, dropped = [], 0
            for e in targets:
                picked, meta = rank.rank(e, cands[e["id"]])
                suggestions += picked
                dropped += len(meta["dropped"])
            prov["rank"] = stamp("rank", rank.provenance, t1)

            conn.execute(
                text("DELETE FROM code_suggestions WHERE document_id = :d"),
                {"d": doc_id},
            )
            conn.execute(
                text(
                    "DELETE FROM pipeline_runs WHERE document_id = :d "
                    "AND stage = ANY(:s)"
                ),
                {"d": doc_id, "s": list(STAGES)},
            )
            for s in suggestions:
                conn.execute(
                    INSERT_SUGGESTION,
                    {
                        "id": uuid.uuid4(),
                        "document_id": doc_id,
                        "entity_id": s["entity_id"],
                        "icd10_code": s["icd10_code"],
                        "description": s["description"],
                        "rank": s["rank"],
                        "raw_score": s["raw_score"],
                        "evidence_spans": json.dumps(s["evidence_spans"]),
                        "provenance": json.dumps(
                            {
                                "retrieve": prov["retrieve"]["model_versions"],
                                "rank": prov["rank"]["model_versions"],
                                "notes": s["notes"],
                                "retriever_score": s["retriever_score"],
                                "cross_encoder": s["cross_encoder"],
                            }
                        ),
                    },
                )
            for p in prov.values():
                conn.execute(
                    INSERT_RUN,
                    {
                        "id": uuid.uuid4(),
                        "document_id": doc_id,
                        "stage": p["stage"],
                        "status": status_ok,
                        "model_versions": json.dumps(p["model_versions"]),
                        "started_at": p["started_at"],
                        "finished_at": p["finished_at"],
                    },
                )
        print(
            f"{doc_id}: {len(targets)} codeable entities -> {len(suggestions)} "
            f"suggestions ({dropped} dropped by the coding conventions)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())