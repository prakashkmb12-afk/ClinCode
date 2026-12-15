"""code_suggestions against the real database. Skipped without DATABASE_URL."""
import json
import os
import uuid
import pytest

pytestmark = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs the stack")

import sqlalchemy as sa  # noqa: E402
from clincode_pipeline.suggest_chart import INSERT_SUGGESTION  # noqa: E402

NOTE = "Acute-on-chronic systolic heart failure. Denies chest pain."


@pytest.fixture()
def chart():
    eng = sa.create_engine(os.environ["DATABASE_URL"])
    doc, ent = uuid.uuid4(), uuid.uuid4()
    with eng.begin() as c:
        c.execute(
            sa.text(
                "INSERT INTO documents (id, doc_type, deid_text, status, "
                "version) VALUES (:i, 'discharge', :t, 'ready', 1)"
            ),
            {"i": doc, "t": NOTE},
        )
        c.execute(
            sa.text(
                "INSERT INTO entities (id, document_id, text, label, start_char, "
                "end_char, section, assertion, normalized_text) VALUES "
                "(:e, :d, 'heart failure', 'condition', 26, 39, 'assessment and plan', "
                "'present', 'heart failure')"
            ),
            {"e": ent, "d": doc},
        )
    yield eng, doc, ent
    with eng.begin() as c:
        for t in ("code_suggestions", "entities", "pipeline_runs"):
            c.execute(sa.text(f"DELETE FROM {t} WHERE document_id = :i"), {"i": doc})
        c.execute(sa.text("DELETE FROM documents WHERE id = :i"), {"i": doc})


def test_suggestion_round_trips_with_null_band(chart):
    eng, doc, ent = chart
    with eng.begin() as c:
        c.execute(
            INSERT_SUGGESTION,
            {
                "id": uuid.uuid4(),
                "document_id": doc,
                "entity_id": ent,
                "icd10_code": "I50.23",
                "description": "Acute on chronic systolic heart failure",
                "rank": 1,
                "raw_score": 0.94,
                "evidence_spans": json.dumps(
                    [{"start": 26, "end": 39, "section": "assessment and plan"}]
                ),
                "provenance": json.dumps({"retrieve": {"engine": "qdrant"}}),
            },
        )
        row = c.execute(
            sa.text(
                "SELECT icd10_code, rank, raw_score, band, calibrated_conf, evidence_spans "
                "FROM code_suggestions WHERE document_id = :d"
            ),
            {"d": doc},
        ).one()
    assert row.icd10_code == "I50.23" and row.rank == 1
    assert row.band is None and row.calibrated_conf is None  # M4 fills these
    assert row.evidence_spans[0]["start"] == 26


def test_rank_is_unique_per_entity(chart):
    eng, doc, ent = chart
    payload = {
        "document_id": doc,
        "entity_id": ent,
        "icd10_code": "I50.23",
        "description": "x",
        "rank": 1,
        "raw_score": 0.9,
        "evidence_spans": json.dumps([{"start": 26, "end": 39}]),
        "provenance": json.dumps({}),
    }
    with eng.begin() as c:
        c.execute(INSERT_SUGGESTION, {"id": uuid.uuid4(), **payload})
    with pytest.raises(sa.exc.IntegrityError):
        with eng.begin() as c:
            c.execute(INSERT_SUGGESTION, {"id": uuid.uuid4(), **payload})