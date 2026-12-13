"""The ONE way an assertion-classifier input is built, used by training and by the
pipeline stage: "[<section>] the +-2-sentence window around the entity, with the
entity wrapped in [E] ... [/E] (added to the tokenizer as special tokens)."
"""
import re

E_OPEN, E_CLOSE = "[E]", "[/E]"
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        if text[start : m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def build_input(
    text: str,
    start: int,
    end: int,
    section: str | None = None,
    spans: list[tuple[int, int]] | None = None,
    k: int = 2,
) -> str:
    spans = spans or sentence_spans(text)
    i = max([j for j, (s, _) in enumerate(spans) if s <= start] or [0])
    lo, hi = spans[max(0, i - k)][0], spans[min(len(spans) - 1, i + k)][1]
    lo, hi = min(lo, start), max(hi, end)
    window = f"{text[lo:start]} {E_OPEN} {text[start:end]} {E_CLOSE} {text[end:hi]}"
    return f"[{(section or 'unknown').strip()}] " + " ".join(window.split())
