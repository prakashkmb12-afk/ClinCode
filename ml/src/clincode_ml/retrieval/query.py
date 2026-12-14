"""How an entity becomes a search query.

Kept in its own module with no Qdrant import, so it can be unit-tested and so
M5's guideline analyst can reuse it without pulling a client into its process.
"""
from __future__ import annotations


def build_query(
    mention: str, section: str | None = None, normalized_text: str | None = None
) -> str:
    """M2 gives each entity a normalized_text (abbreviations expanded) and a
    section. Both go into the query: 'MS' in a medications section is morphine
    sulfate, and the section is the only thing that says so.
    """
    parts = [normalized_text or mention]
    if normalized_text and normalized_text.lower() != str(mention).lower():
        parts.append(mention)
    if section and section != "unknown":
        parts.append(section)
    return " ".join(dict.fromkeys(p for p in parts if p))