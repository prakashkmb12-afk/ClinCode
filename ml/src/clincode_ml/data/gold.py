"""Annotated-document JSONL: one document per line,
{"document_id": str, "text": <deid_text>, "entities": [
  {"start": int, "end": int, "label": <ENTITY_LABELS>, "assertion": <ASSERTIONS>,
   "section": str (optional)}]}

Offsets index documents.deid_text (Decision D3). Gold documents are split into val/test
by a hash of document_id, so the split never changes when files are re-exported.

python -m clincode_ml.data.gold data/annotation/gold.jsonl data/annotation/train.jsonl
"""
import hashlib
import json
import sys
from collections import Counter

from ..labels import ASSERTIONS, ENTITY_LABELS, MIN_SUPPORT


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, docs) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def split_of(document_id: str) -> str:
    return "val" if int(hashlib.sha1(document_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def validate(docs: list[dict]) -> list[str]:
    errors, seen = [], set()
    for d in docs:
        did, text = d.get("document_id"), d.get("text", "")
        if not did or did in seen:
            errors.append(f"missing or duplicate document_id: {did!r}")
        seen.add(did)
        prev_end = -1
        for e in sorted(d.get("entities", []), key=lambda e: e["start"]):
            where = f"{did} [{e.get('start')}:{e.get('end')}]"
            if not (0 <= e["start"] < e["end"] <= len(text)):
                errors.append(f"{where} span outside text")
            elif text[e["start"] : e["end"]] != text[e["start"] : e["end"]].strip():
                errors.append(f"{where} span has leading/trailing whitespace")
            if e.get("label") not in ENTITY_LABELS:
                errors.append(f"{where} bad label {e.get('label')!r}")
            if e.get("assertion") not in ASSERTIONS:
                errors.append(f"{where} bad assertion {e.get('assertion')!r}")
            if e["start"] < prev_end:
                errors.append(f"{where} overlaps the previous entity (BIO cannot encode overlaps)")
            prev_end = max(prev_end, e["end"])
    return errors


def report(gold: list[dict], train: list[dict] | None = None) -> tuple[dict, list[str]]:
    problems = validate(gold) + (validate(train) if train else [])
    splits = Counter(split_of(d["document_id"]) for d in gold)
    labels = Counter(e["label"] for d in gold for e in d["entities"])
    asserts = Counter(e["assertion"] for d in gold for e in d["entities"])
    for a in ASSERTIONS:
        if asserts[a] < MIN_SUPPORT:
            problems.append(f"gold has {asserts[a]} {a} examples (< {MIN_SUPPORT})")
    if train:
        overlap = {d["document_id"] for d in gold} & {d["document_id"] for d in train}
        if overlap:
            problems.append(f"{len(overlap)} documents are in BOTH gold and train")
    return {
        "docs": len(gold),
        "splits": dict(splits),
        "labels": dict(labels),
        "assertions": dict(asserts),
    }, problems


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    gold = read_jsonl(argv[0])
    train = read_jsonl(argv[1]) if len(argv) > 1 else None
    stats, problems = report(gold, train)
    print(json.dumps(stats, indent=2))
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
