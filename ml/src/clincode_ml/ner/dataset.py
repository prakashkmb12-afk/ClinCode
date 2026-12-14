"""Character spans <-> word-level BIO tags over overlapping 512-token windows.

Shared by training (encode_doc with entities) and inference (stages/ner.py), so the
alignment rules are identical in both:
- labels sit on the FIRST sub-token of each word; other sub-tokens get -100;
- a word belongs to the first entity it overlaps: first such word B-, later ones I-;
- windows overlap by STRIDE tokens (Decision D4); word ids are global across windows.
An entity whose edges fall inside a word (e.g. "pneumonia" in "bronchopneumonia") cannot
be represented exactly - encode_doc counts these so you can fix the annotation.
"""
from dataclasses import dataclass, field

from ..labels import BIO_TAGS, TAG2ID

MAX_LEN = 512
STRIDE = 128


@dataclass
class Encoded:
    windows: list[dict]                      # input_ids, attention_mask, word_ids, labels?
    word_spans: dict[int, tuple[int, int]]   # word id -> (char start, char end)
    misaligned: list[dict] = field(default_factory=list)


def encode_doc(
    tokenizer,
    text: str,
    entities: list[dict] | None = None,
    max_len: int = MAX_LEN,
    stride: int = STRIDE,
) -> Encoded:
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    word_spans: dict[int, tuple[int, int]] = {}
    for w in range(len(enc["input_ids"])):
        for wid, (s, e) in zip(enc.word_ids(w), enc["offset_mapping"][w]):
            if wid is None:
                continue
            ps, pe = word_spans.get(wid, (s, e))
            word_spans[wid] = (min(ps, s), max(pe, e))

    word_tag: dict[int, str] = {}
    misaligned = []
    if entities is not None:
        ordered = sorted(word_spans.items(), key=lambda kv: kv[1][0])
        for ent in sorted(entities, key=lambda x: x["start"]):
            words = [
                wid
                for wid, (ws, we) in ordered
                if ws < ent["end"] and we > ent["start"] and wid not in word_tag
            ]
            if not words:
                misaligned.append(ent)
                continue
            first, last = word_spans[words[0]], word_spans[words[-1]]
            if first[0] != ent["start"] or last[1] != ent["end"]:
                misaligned.append(ent)
            lab = ent["label"].upper()
            for i, wid in enumerate(words):
                word_tag[wid] = f"{'B' if i == 0 else 'I'}-{lab}"

    windows = []
    for w in range(len(enc["input_ids"])):
        word_ids = enc.word_ids(w)
        row = {
            "input_ids": enc["input_ids"][w],
            "attention_mask": enc["attention_mask"][w],
            "word_ids": word_ids,
        }
        if entities is not None:
            labels, prev = [], None
            for wid in word_ids:
                if wid is None or wid == prev:
                    labels.append(-100)
                else:
                    labels.append(TAG2ID[word_tag.get(wid, "O")])
                prev = wid
            row["labels"] = labels
        windows.append(row)
    return Encoded(windows, word_spans, misaligned)


def decode(
    word_tags: dict[int, str],
    word_spans: dict[int, tuple[int, int]],
    word_conf: dict[int, float] | None = None,
) -> list[dict]:
    """Word-level tags -> character-span entities. An I tag that does not continue an
    open entity of the same label starts a new one (lenient, like seqeval's default).
    """
    out, cur = [], None
    for wid in sorted(word_tags, key=lambda w: word_spans[w][0]):
        tag = word_tags[wid]
        if tag == "O":
            cur = None
            continue
        prefix, lab = tag.split("-", 1)
        s, e = word_spans[wid]
        if prefix == "I" and cur is not None and cur["label"] == lab.lower():
            cur["end"] = e
            cur["_conf"].append(word_conf.get(wid, 1.0) if word_conf else 1.0)
        else:
            cur = {
                "start": s,
                "end": e,
                "label": lab.lower(),
                "_conf": [word_conf.get(wid, 1.0) if word_conf else 1.0],
            }
            out.append(cur)
    for ent in out:
        conf = ent.pop("_conf")
        ent["conf"] = float(sum(conf) / len(conf))
    return out


def gold_word_tags(encoded: Encoded) -> dict[int, str]:
    """Recover word-level tags from encoded training windows (first sub-tokens)."""
    tags = {}
    for row in encoded.windows:
        for wid, lab in zip(row["word_ids"], row["labels"]):
            if wid is not None and lab != -100:
                tags[wid] = BIO_TAGS[lab]
    return tags
