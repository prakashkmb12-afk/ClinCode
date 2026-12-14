"""Run M2's NLP stages on stored charts and write entities (+ provenance).

python -m clincode_pipeline.run_chart <document_id> [<document_id>...]

sectionize (M1) -> ner -> assertion -> normalize. Re-running a chart replaces its entities
(idempotent). ALL entities are stored with their assertion so the console can show the
negated ones; codeable() is the FR-8 filter M3 applies before retrieval.
"""
import json
import sys
import uuid
from datetime import datetime, timezone

from loguru import logger
from sqlalchemy import create_engine, text

from . import config
from .provenance import stamp
from .stages.assertion import AssertionStage
from .stages.ner import NerStage
from .stages.normalize import Normalizer, codeable

STAGES = ("ner", "assertion", "normalize")


def ml_sections(deid_text: str) -> list[tuple[str, int, int]]:
    """Adapter over M1's sectionizer. Accepts objects with name/start/end, dicts with those
    keys, or (name, start, end) tuples. Edit the import if M1 named the function differently.
    """
    try:
        from .stages.sectionize import sectionize
    except ImportError:
        logger.warning("M1 sectionizer not importable; every entity gets section 'unknown'")
        return [("unknown", 0, len(deid_text))]
    out = []
    for s in sectionize(deid_text):
        if isinstance(s, dict):
            out.append((s["name"], s["start"], s["end"]))
        elif isinstance(s, tuple):
            out.append(tuple(s))
        else:
            out.append((s.name, s.start, s.end))
    return out


def section_at(sections, pos: int) -> str:
    for name, s, e in sections:
        if s <= pos < e:
            return str(name).lower()[:64]
    return "unknown"


def analyse(deid_text: str, ner, assertion, normalizer, sections) -> tuple[list[dict], dict]:
    t0 = datetime.now(timezone.utc)
    ents = ner.predict(deid_text)
    for e in ents:
        e["section"] = section_at(sections, e["start"])
    prov = {"ner": stamp("ner", ner.provenance, t0)}

    t1 = datetime.now(timezone.utc)
    ents = assertion.predict(deid_text, ents) if ents else []
    prov["assertion"] = stamp("assertion", assertion.provenance, t1)

    t2 = datetime.now(timezone.utc)
    ents = normalizer.apply(ents)
    prov["normalize"] = stamp("normalize", {"dictionary": normalizer.version}, t2)

    for e in ents:
        assert deid_text[e["start"] : e["end"]] == e["text"], "span integrity violated"
    return ents, prov


INSERT_ENTITY = text(
    """
    INSERT INTO entities (id, document_id, text, label, start_char, end_char, section,
                          assertion, concept_id, ner_conf, normalized_text)
    VALUES (:id, :document_id, :text, :label, :start, :end, :section, :assertion,
            :concept_id, :conf, :normalized_text)
    """
)

INSERT_RUN = text(
    """
    INSERT INTO pipeline_runs (id, document_id, stage, status, model_versions, started_at, finished_at)
    VALUES (:id, :document_id, :stage, :status, CAST(:model_versions AS jsonb), :started_at, :finished_at)
    """
)


def persist(conn, document_id, ents, prov) -> None:
    conn.execute(text("DELETE FROM entities WHERE document_id = :d"), {"d": document_id})
    conn.execute(
        text("DELETE FROM pipeline_runs WHERE document_id = :d AND stage = ANY(:s)"),
        {"d": document_id, "s": list(STAGES)},
    )
    for e in ents:
        conn.execute(
            INSERT_ENTITY,
            {
                "id": uuid.uuid4(),
                "document_id": document_id,
                **{
                    k: e.get(k)
                    for k in (
                        "text",
                        "label",
                        "start",
                        "end",
                        "section",
                        "assertion",
                        "concept_id",
                        "conf",
                        "normalized_text",
                    )
                },
            },
        )
    for p in prov.values():
        conn.execute(
            INSERT_RUN,
            {
                "id": uuid.uuid4(),
                "document_id": document_id,
                "stage": p["stage"],
                "status": config.RUN_STATUS_OK,
                "model_versions": json.dumps(p["model_versions"]),
                "started_at": p["started_at"],
                "finished_at": p["finished_at"],
            },
        )


def main(argv=None) -> int:
    ids = argv or sys.argv[1:]
    if not ids:
        print(__doc__)
        return 2
    engine = create_engine(config.DATABASE_URL)
    ner, assertion, normalizer = NerStage(), AssertionStage(), Normalizer()
    for doc_id in ids:
        with engine.begin() as conn:
            row = conn.execute(
                text("SELECT deid_text FROM documents WHERE id = :d"), {"d": doc_id}
            ).first()
            if row is None or not row[0]:
                print(f"{doc_id}: no deid_text - run M1's de-identification first")
                continue
            ents, prov = analyse(row[0], ner, assertion, normalizer, ml_sections(row[0]))
            persist(conn, doc_id, ents, prov)
            kept = codeable(ents, config.INCLUDE_HISTORICAL)
            names = ", ".join(e["text"] for e in kept)[:120]
            print(f"{doc_id}: {len(ents)} entities, {len(kept)} codeable ({names})")
    return 0


if __name__ == "__main__":
    sys.exit(main())