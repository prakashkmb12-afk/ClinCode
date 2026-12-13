import pathlib

import pytest

from tests.m2.support import make_assertion_model, make_ner_model, make_tokenizer


@pytest.fixture(scope="session")
def models(tmp_path_factory):
    """Tiny ONNX NER + assertion models with the production I/O contract."""
    root = tmp_path_factory.mktemp("models")
    ner_dir, as_dir = root / "ner", root / "assertion"
    ner_dir.mkdir()
    as_dir.mkdir()
    tok = make_tokenizer(ner_dir)
    tok.save_pretrained(as_dir)
    rules = {}
    for word, tag in [
        ("heart", "B-CONDITION"),
        ("failure", "I-CONDITION"),
        ("chest", "B-CONDITION"),
        ("pain", "I-CONDITION"),
        ("diabetes", "B-CONDITION"),
        ("metformin", "B-MEDICATION"),
    ]:
        pieces = tok.tokenize(word)
        rules[pieces[0]] = tag
        for p in pieces[1:]:
            rules[p] = tag
    make_ner_model(ner_dir, tok, rules)
    cues = {}
    for word, label in [("denies", "absent"), ("family", "family"), ("possible", "possible")]:
        cues[tok.tokenize(word)[0]] = label
    make_assertion_model(as_dir, tok, cues)
    return pathlib.Path(ner_dir), pathlib.Path(as_dir)