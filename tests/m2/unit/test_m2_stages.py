"""Pipeline stages with tiny ONNX models (same I/O contract as the exported BERT models):
offsets index deid_text exactly, window merging works, the spec's scenario sentence gets
present / absent / family, normalization never moves spans, FR-8 filter.
"""
from clincode_ml.assertion.augment import examples
from clincode_ml.assertion.context import E_CLOSE, E_OPEN, build_input, sentence_spans
from clincode_pipeline import config
from clincode_pipeline.run_chart import analyse
from clincode_pipeline.stages.assertion import AssertionStage
from clincode_pipeline.stages.ner import NerStage
from clincode_pipeline.stages.normalize import Normalizer, codeable

SCENARIO = (
    "Acute-on-chronic systolic heart failure. Denies chest pain. "
    "Family history of diabetes."
)


def test_ner_offsets_index_deid_text(models):
    ents = NerStage(str(models[0])).predict(SCENARIO)
    assert [e["text"] for e in ents] == ["heart failure", "chest pain", "diabetes"]
    for e in ents:
        assert SCENARIO[e["start"] : e["end"]] == e["text"] and 0 <= e["conf"] <= 1


def test_ner_long_note_across_windows(models, monkeypatch):
    import clincode_ml.ner.dataset as ds

    monkeypatch.setattr(ds, "MAX_LEN", 48)
    monkeypatch.setattr(ds, "STRIDE", 12)
    monkeypatch.setattr(ds.encode_doc, "__defaults__", (None, 48, 12))
    note = " ".join([SCENARIO] * 30)
    ents = NerStage(str(models[0])).predict(note)
    assert len(ents) == 90
    assert all(note[e["start"] : e["end"]] == e["text"] for e in ents)


def test_context_markers_and_sections():
    spans = sentence_spans(SCENARIO)
    assert len(spans) == 3
    s = build_input(SCENARIO, 48, 58, "Review of Systems", spans)
    assert s.startswith("[Review of Systems]") and f"{E_OPEN} chest pain {E_CLOSE}" in s


def test_augment_offsets_are_exact():
    for x in examples(per_class=20):
        surface = x["text"][x["start"] : x["end"]]
        assert surface.lower() in (
            c.lower()
            for c in __import__(
                "clincode_ml.assertion.augment", fromlist=["CONDITIONS"]
            ).CONDITIONS
        )


FILL = " Vitals stable. Labs reviewed. Plan discussed. "
SPACED = (
    "Acute-on-chronic systolic heart failure."
    + FILL
    + "Denies chest pain."
    + FILL
    + "Family history of diabetes."
)


def test_scenario_end_to_end(models):
    # The tiny assertion model is a bag-of-cues lookup over the whole input, so the cue
    # sentences are spaced beyond the +-2-sentence window; the real model reads the [E]
    # markers and is checked on the unspaced sentence in Step 2.10 with run_chart.
    ner, assertion = NerStage(str(models[0])), AssertionStage(str(models[1]))
    ents, prov = analyse(
        SPACED, ner, assertion, Normalizer(), [("assessment and plan", 0, len(SPACED))]
    )
    got = {e["text"]: e["assertion"] for e in ents}
    assert got == {"heart failure": "present", "chest pain": "absent", "diabetes": "family"}
    assert [e["text"] for e in codeable(ents)] == ["heart failure"]
    assert set(prov) == {"ner", "assertion", "normalize"}
    assert prov["ner"]["model_versions"]["engine"] == "onnx"


def test_normalizer_expands_without_moving_spans():
    n = Normalizer()
    assert n.normalize("CHF", None) == {
        "normalized_text": "congestive heart failure",
        "concept_id": "CC000001",
        "flags": [],
    }
    amb = n.normalize("MS", "assessment and plan")
    assert amb["normalized_text"] == "ms" and amb["flags"] == ["ambiguous: MS"]
    assert n.normalize("MS", "medications")["normalized_text"] == "morphine sulfate"
    assert n.normalize("Acute-on-chronic systolic heart failure", None)["concept_id"] == "CC000002"
    e = {"text": "HTN", "start": 5, "end": 8, "section": None}
    assert {k: v for k, v in n.apply([e])[0].items() if k in e} == e


def test_codeable_filter_respects_historical_flag():
    ents = [{"assertion": a} for a in ("present", "historical", "absent", "family")]
    assert len(codeable(ents)) == 1 and len(codeable(ents, include_historical=True)) == 2


def test_missing_model_uses_fallback_provenance(tmp_path):
    stage = NerStage(str(tmp_path / "does-not-exist"))
    assert stage.provenance["engine"] == "scispacy" and stage.provenance["fallback"]
    assert config.SCISPACY_MODEL == "en_ner_bc5cdr_md"