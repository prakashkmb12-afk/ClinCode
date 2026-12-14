"""The (mention -> code) gold set and its validation.

M2's gold charts carry entities with assertions. M3 needs one more column on the
coded ones: the ICD-10 code a certified coder assigned. Annotate it on the SAME
charts, so the end-to-end evaluation in M6 can chain the two without re-annotating.

python -m clincode_ml.evaluation.gold_pairs data/annotation/gold_codes.jsonl
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

from ..retrieval.hierarchy import Hierarchy, is_valid, normalise

MIN_PAIRS = 150
MIN_CHAPTERS = 8


def read(path) -> list[dict]:
    return [
        json.loads(line)
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate(pairs: list[dict], hierarchy=None) -> list[str]:
    """One line per pair: {document_id, mention, section, start, end, code}.
    The split re-uses M2's hash of document_id, so a chart that was in the NER
    val half stays in the retrieval val half and nothing leaks between milestones.
    """
    problems, seen = [], set()
    for p in pairs:
        key = (p.get("document_id"), p.get("start"), p.get("end"))
        where = f"{p.get('document_id')}[{p.get('start')}:{p.get('end')}]"
        if None in key:
            problems.append(f"{where} missing document_id/start/end")
        if key in seen:
            problems.append(f"{where} duplicate mention")
        seen.add(key)
        if not p.get("mention"):
            problems.append(f"{where} empty mention")
        code = normalise(p.get("code", ""))
        if not is_valid(code):
            problems.append(f"{where} '{p.get('code')}' is not a well-formed ICD-10 code")
        elif hierarchy is not None:
            rec = hierarchy.get(code)
            if rec is None:
                problems.append(f"{where} {code} is not in the loaded ICD-10 tables")
            elif not rec["billable"]:
                problems.append(
                    f"{where} {code} is not billable - a gold code must be "
                    f"one a claim can carry"
                )
    if len(pairs) < MIN_PAIRS:
        problems.append(
            f"{len(pairs)} pairs (< {MIN_PAIRS}): too few to trust "
            f"recall@5 to two decimal places"
        )
    chapters = {normalise(p.get("code", "x00"))[:1] for p in pairs}
    if len(chapters) < MIN_CHAPTERS:
        problems.append(
            f"only {len(chapters)} ICD-10 letters represented "
            f"(< {MIN_CHAPTERS}): the gold set is too narrow"
        )
    return problems


def report(pairs: list[dict]) -> dict:
    return {
        "pairs": len(pairs),
        "documents": len({p.get("document_id") for p in pairs}),
        "distinct_codes": len({normalise(p.get("code", "")) for p in pairs}),
        "letters": dict(Counter(normalise(p.get("code", "x"))[:1] for p in pairs)),
        "sections": dict(Counter(p.get("section", "unknown") for p in pairs)),
    }


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    pairs = read(argv[0])
    print(json.dumps(report(pairs), indent=2))
    codes_path = pathlib.Path("data/processed/icd10_codes.jsonl")
    hierarchy = None
    if codes_path.exists():
        records = [
            json.loads(line)
            for line in codes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        hierarchy = Hierarchy.from_records(records)
    problems = validate(pairs, hierarchy)
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())