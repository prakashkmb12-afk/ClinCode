"""run_chart against the real database with tiny models: entities written with exact
offsets, normalized_text filled, provenance rows in pipeline_runs, re-run idempotent.
Skipped without DATABASE_URL. Cleans up its own document.
"""
import os
import uuid

import pytest

pytestmark = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs the stack")

from sqlalchemy import create_engine, text  # noqa: E402

from clincode_pipeline.run_chart import analyse, persist  # noqa: E402
from clincode_pipeline.stages.assertion import AssertionStage  # noqa: E402
from clincode_pipeline.stages.ner import NerStage  # noqa: E402
from clincode_pipeline.stages.normalize import Normalizer  # noqa: E402

NOTE = "Acute-on-chronic systolic heart failure. Started metformin daily."


@pytest.fixture()
def doc():
    eng = create_engine(os.environ["DATABASE_URL"])
    did = uuid.uuid4()
    with eng.begin() as c:
        c.execute(
            text(
                "INSERT INTO documents (id, doc_type, deid_text, status, version) "
                "VALUES (:i, 'discharge', :t, 'ready', 1)"
            ),
            {"i": did, "t": NOTE},
        )
    yield eng, did
    with eng.begin() as c:
        for t in ("entities", "pipeline_runs"):
            c.execute(text(f"DELETE FROM {t} WHERE document_id = :i"), {"i": did})
        c.execute(text("DELETE FROM documents WHERE id = :i"), {"i": did})


def test_persist_is_idempotent_with_provenance(doc, models):
    eng, did = doc
    ner, asr, norm = NerStage(str(models[0])), AssertionStage(str(models[1])), Normalizer()
    for _ in range(2):  # second run replaces the first
        ents, prov = analyse(NOTE, ner, asr, norm, [("hospital course", 0, len(NOTE))])
        with eng.begin() as c:
            persist(c, did, ents, prov)
    with eng.begin() as c:
        rows = c.execute(
            text(
                "SELECT text, label, start_char, end_char, assertion, "
                "normalized_text, section FROM entities WHERE document_id = :i "
                "ORDER BY start_char"
            ),
            {"i": did},
        ).all()
        runs = c.execute(
            text(
                "SELECT stage, model_versions FROM pipeline_runs "
                "WHERE document_id = :i ORDER BY stage"
            ),
            {"i": did},
        ).all()
    assert [(r.text, r.label) for r in rows] == [
        ("heart failure", "condition"),
        ("metformin", "medication"),
    ]
    assert all(NOTE[r.start_char : r.end_char] == r.text for r in rows)
    assert rows[0].normalized_text == "heart failure" and rows[0].section == "hospital course"
    assert [r.stage for r in runs] == ["assertion", "ner", "normalize"]
    assert runs[1].model_versions["engine"] == "onnx"