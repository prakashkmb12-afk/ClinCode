"""ICD-10 coding conventions as pure functions (FR-11).

This is the file that makes ClinCode a coding system rather than a search box.
Everything here is deterministic, documented in docs/coding_rules.md, and tested
against real code pairs - because a reranker that proposes two Excludes1 codes
together is not a ranking problem, it is a billing error.
"""
from __future__ import annotations

import re
from .hierarchy import Hierarchy, normalise

LATERALITY = {
    "right": "right",
    "left": "left",
    "bilateral": "bilateral",
    "rt": "right",
    "lt": "left",
    "both": "bilateral",
}

ENCOUNTER = {
    "initial": "A",
    "subsequent": "D",
    "sequela": "S",
    "follow-up": "D",
    "follow up": "D",
}

ACUITY = {"acute", "chronic", "acute on chronic", "acute-on-chronic"}


def detect_modifiers(text: str) -> dict:
    """Laterality, encounter type and acuity, read from the mention and its sentence.
    These are hints for ranking, never inventions: a code is only refined to a more
    specific sibling when the sibling's own description contains the hint.
    """
    cleaned = re.sub(r"[^a-z\- ]", " ", str(text).lower())
    collapsed = re.sub(r"\s+", " ", cleaned).strip()
    low = f" {collapsed} "
    found = {"laterality": None, "encounter": None, "acuity": None}
    for word, value in LATERALITY.items():
        if f" {word} " in low:
            found["laterality"] = value
            break
    for word, value in ENCOUNTER.items():
        if f" {word} " in low:
            found["encounter"] = value
            break
    for word in sorted(ACUITY, key=len, reverse=True):
        if f" {word} " in low:
            found["acuity"] = word.replace("-", " ")
            break
    return found


def modifier_bonus(description: str, modifiers: dict) -> float:
    """Small additive bonus when a candidate's own description matches a detected
    modifier. Deliberately small - it breaks ties between siblings, it does not
    overturn the reranker.
    """
    d = str(description).lower()
    bonus = 0.0
    if modifiers.get("laterality") and modifiers["laterality"] in d:
        bonus += 0.05
    if modifiers.get("acuity") and modifiers["acuity"] in d:
        bonus += 0.05
    if modifiers.get("encounter") and normalise(d)[-1:] == modifiers["encounter"]:
        bonus += 0.02
    return bonus


def order(candidate: dict) -> tuple:
    """The one sort key used after billability is known. Billability is a HARD
    constraint, not a penalty: an unbillable header outranking a billable child
    because its score was 0.35 higher is exactly the bug a score penalty hides.
    """
    return (0 if candidate.get("billable", True) else 1, -candidate["score"])


def prefer_specific(
    candidates: list[dict], hierarchy: Hierarchy, margin: float = 0.03
) -> list[dict]:
    """ICD-10 requires the most specific code the documentation supports. When a
    candidate is an ancestor of another candidate scored within 'margin' of it, the
    ancestor is demoted - the deeper code is at least as well supported and is the
    billable one. The ancestor is kept in the list, not deleted: the coder may still
    pick it when the note really is that vague.
    """
    out = sorted(candidates, key=lambda c: -c["score"])
    by_code = {normalise(c["code"]): c for c in out}
    for code, cand in by_code.items():
        for other in hierarchy.descendants(code):
            rival = by_code.get(other)
            if rival and rival["score"] >= cand["score"] - margin:
                cand["score"] -= 0.10
                cand.setdefault("notes", []).append(f"less specific than {other}")
                break
    return sorted(out, key=lambda c: -c["score"])


def demote_unbillable(candidates: list[dict], hierarchy: Hierarchy) -> list[dict]:
    """A category header such as E11 cannot be submitted on a claim. It stays in the
    list - the coder may need to see that it was considered - but it sorts below
    every billable candidate, whatever its score.
    """
    out = []
    for c in candidates:
        billable = hierarchy.is_billable(c["code"])
        out.append(
            {
                **c,
                "billable": billable,
                "notes": [*c.get("notes", [])] + ([] if billable else ["not billable"]),
            }
        )
    return sorted(out, key=order)


def resolve_excludes1(candidates: list[dict], hierarchy: Hierarchy) -> list[dict]:
    """Excludes1 means 'never code both'. Walking the list best-first, any candidate
    that conflicts with something already kept is removed and the reason recorded -
    silently reordering them would hide a real documentation problem from the coder.
    """
    kept: list[dict] = []
    for cand in sorted(candidates, key=order):
        clash = next(
            (k for k in kept if hierarchy.conflicts(k["code"], cand["code"])),
            None,
        )
        if clash is None:
            kept.append(cand)
        else:
            cand.setdefault("notes", []).append(
                f"dropped: Excludes1 conflict with {clash['code']}"
            )
            cand["excluded_by"] = clash["code"]
    return kept


def apply_all(
    candidates: list[dict],
    hierarchy: Hierarchy,
    mention_text: str,
    context: str = "",
) -> tuple[list[dict], dict]:
    """The full post-processing chain in the order the conventions require:
    modifiers -> specificity -> billability -> Excludes1. Returns the surviving
    candidates and the dropped ones, so the console can show a coder WHY a plausible
    code is missing.
    """
    modifiers = detect_modifiers(f"{mention_text} {context}")
    scored = [
        {
            **c,
            "score": c["score"] + modifier_bonus(c.get("description", ""), modifiers),
        }
        for c in candidates
    ]
    scored = prefer_specific(scored, hierarchy)
    scored = demote_unbillable(scored, hierarchy)
    kept = resolve_excludes1(scored, hierarchy)
    dropped = [c for c in scored if c not in kept]
    return kept, {"modifiers": modifiers, "dropped": dropped}