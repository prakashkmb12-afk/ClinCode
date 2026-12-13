"""Span <-> BIO alignment: exact round trip, long documents across windows, and honest
reporting of entities whose edges fall inside a word.
"""
from clincode_ml.labels import TAG2ID
from clincode_ml.ner.dataset import decode, encode_doc, gold_word_tags
from tests.m2.support import make_tokenizer

TEXT = "Acute-on-chronic systolic heart failure. Denies chest pain. Family history of diabetes."
ENTS = [
    {"start": 0, "end": 39, "label": "condition"},
    {"start": 48, "end": 58, "label": "condition"},
    {"start": 78, "end": 86, "label": "condition"},
]


def test_round_trip_exact(tmp_path):
    tok = make_tokenizer(tmp_path)
    enc = encode_doc(tok, TEXT, ENTS)
    assert enc.misaligned == []
    spans = [
        (e["start"], e["end"], e["label"])
        for e in decode(gold_word_tags(enc), enc.word_spans)
    ]
    assert spans == [(e["start"], e["end"], e["label"]) for e in ENTS]


def test_long_document_spans_windows(tmp_path):
    tok = make_tokenizer(tmp_path)
    text = " ".join([TEXT] * 40)  # far beyond one 64-token window
    ents = [
        {
            **e,
            "start": e["start"] + k * (len(TEXT) + 1),
            "end": e["end"] + k * (len(TEXT) + 1),
        }
        for k in range(40)
        for e in ENTS
    ]
    enc = encode_doc(tok, text, ents, max_len=64, stride=16)
    assert len(enc.windows) > 5 and enc.misaligned == []
    got = decode(gold_word_tags(enc), enc.word_spans)
    assert [(e["start"], e["end"]) for e in got] == [(e["start"], e["end"]) for e in ents]


def test_labels_only_on_first_subtoken(tmp_path):
    tok = make_tokenizer(tmp_path)
    w = encode_doc(tok, TEXT, ENTS).windows[0]
    prev = None
    for wid, lab in zip(w["word_ids"], w["labels"]):
        if wid is None or wid == prev:
            assert lab == -100
        prev = wid
    assert TAG2ID["B-CONDITION"] in w["labels"]


def test_mid_word_entity_is_reported(tmp_path):
    tok = make_tokenizer(tmp_path)
    text = "Bronchopneumonia noted."
    enc = encode_doc(tok, text, [{"start": 6, "end": 16, "label": "condition"}])
    assert len(enc.misaligned) == 1
