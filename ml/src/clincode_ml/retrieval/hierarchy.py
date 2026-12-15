"""The ICD-10-CM code tree, as pure functions over code strings.

Everything the ranking stage needs to reason about a code's neighbourhood lives
here: who its parent is, which siblings differ only in specificity, whether it can
be billed, and which codes it must never be billed with. No database, no Qdrant, no
network - so every rule in docs/coding_rules.md gets a unit test with a real code.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CODE_RE = re.compile(r"^[A-TV-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")


def normalise(code: str) -> str:
    """Strip the dot and upper-case, then put the dot back after three characters.
    Source files and clinical notes disagree about the dot - the index must not.
    """
    raw = str(code).strip().upper().replace(".", "")
    return raw if len(raw) <= 3 else f"{raw[:3]}.{raw[3:]}"


def is_valid(code: str) -> bool:
    return bool(CODE_RE.match(normalise(code)))


def category(code: str) -> str:
    """The 3-character category - E11 for E11.21. Hard negatives are mined inside it."""
    return normalise(code)[:3]


def parent(code: str) -> str | None:
    """E11.21 -> E11.2 -> E11 -> None."""
    c = normalise(code)
    if "." not in c:
        return None
    head, tail = c.split(".", 1)
    return head if len(tail) <= 1 else normalise(head + tail[:-1])


def ancestors(code: str) -> list[str]:
    out, cur = [], parent(code)
    while cur:
        out.append(cur)
        cur = parent(cur)
    return out


def depth(code: str) -> int:
    """Characters after the category. Deeper means more specific."""
    c = normalise(code)
    return 0 if "." not in c else len(c.split(".", 1)[1])


@dataclass
class Hierarchy:
    """Built once from the ICD-10-CM tables and held in memory - the whole tree is
    about 95k rows, which is nothing, and every lookup downstream is then O(1).
    """

    codes: dict[str, dict]
    children: dict[str, list[str]] = field(default_factory=dict)
    excludes1: dict[str, set] = field(default_factory=dict)

    @classmethod
    def from_records(cls, records) -> "Hierarchy":
        codes = {normalise(r["code"]): dict(r, code=normalise(r["code"])) for r in records}
        children: dict[str, list[str]] = {}
        for c in codes:
            p = parent(c)
            if p is not None:
                children.setdefault(p, []).append(c)
        ex = {
            c: {normalise(x) for x in (codes[c].get("excludes1") or [])}
            for c in codes
        }
        return cls(codes, {k: sorted(v) for k, v in children.items()}, ex)

    def get(self, code: str) -> dict | None:
        return self.codes.get(normalise(code))

    def is_billable(self, code: str) -> bool:
        rec = self.get(code)
        return bool(rec and rec.get("billable"))

    def siblings(self, code: str) -> list[str]:
        p = parent(code)
        return [c for c in self.children.get(p, []) if c != normalise(code)] if p else []

    def descendants(self, code: str) -> list[str]:
        out, stack = [], list(self.children.get(normalise(code), []))
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack += self.children.get(cur, [])
        return sorted(out)

    def billable_leaves(self, code: str) -> list[str]:
        c = normalise(code)
        if self.is_billable(c) and not self.children.get(c):
            return [c]
        return [d for d in self.descendants(c) if self.is_billable(d)]

    def neighbourhood(self, code: str) -> dict:
        """Parent, specific siblings and Excludes1 partners - the context the M5
        guideline analyst reasons over, and the context the reranker is shown.
        """
        c = normalise(code)
        return {
            "code": c,
            "parent": parent(c),
            "siblings": self.siblings(c),
            "children": self.children.get(c, []),
            "excludes1": sorted(self.excludes1.get(c, set())),
        }

    def conflicts(self, a: str, b: str) -> bool:
        """Excludes1 is symmetric in effect even when the tables only state it one
        way, and it is inherited: a note on E11 excludes everything under E11.
        """
        a, b = normalise(a), normalise(b)
        a_scope = {a, *ancestors(a)}
        b_scope = {b, *ancestors(b)}
        for x in a_scope:
            if self.excludes1.get(x, set()) & b_scope:
                return True
        for x in b_scope:
            if self.excludes1.get(x, set()) & a_scope:
                return True
        return False