"""BM25-style sparse vectors, computed in this repo rather than by a model.

Qdrant stores sparse vectors as (indices, values). A learned sparse encoder would
be another GPU dependency for very little gain on 95k short code descriptions,
while BM25 term weights are deterministic, inspectable and - the reason that
matters here - identical at index time and query time because both call this file.
"""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")
K1, B = 1.5, 0.75


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def term_id(term: str) -> int:
    """Stable 32-bit hash so index and query agree without shipping a vocabulary
    file. Collisions at this scale are rare and cost a little precision, never
    correctness - the dense side and the reranker both still see the real text.
    """
    h = 2166136261
    for ch in term.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


class Bm25:
    def __init__(self, k1: float = K1, b: float = B):
        self.k1, self.b = k1, b
        self.df: Counter = Counter()
        self.n_docs = 0
        self.avg_len = 1.0

    def fit(self, docs) -> "Bm25":
        lengths = []
        for d in docs:
            toks = tokenize(d)
            lengths.append(len(toks))
            self.df.update(set(toks))
        self.n_docs = len(lengths)
        self.avg_len = (sum(lengths) / len(lengths)) if lengths else 1.0
        return self

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def document_vector(self, text: str) -> dict:
        toks = tokenize(text)
        tf = Counter(toks)
        dl = len(toks) or 1
        denom_len = self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1.0))
        out = {}
        for term, f in tf.items():
            weight = self.idf(term) * (f * (self.k1 + 1)) / (f + denom_len)
            out[term_id(term)] = float(weight)
        return out

    def query_vector(self, text: str) -> dict:
        """Query side carries IDF only - the document side already carries the
        saturation term. Weighting both would square the IDF.
        """
        return {term_id(t): float(self.idf(t)) for t in set(tokenize(text))}

    def state(self) -> dict:
        return {
            "k1": self.k1,
            "b": self.b,
            "n_docs": self.n_docs,
            "avg_len": self.avg_len,
            "df": dict(self.df),
        }

    @classmethod
    def load(cls, state: dict) -> "Bm25":
        obj = cls(state["k1"], state["b"])
        obj.df = Counter(state["df"])
        obj.n_docs = state["n_docs"]
        obj.avg_len = state["avg_len"]
        return obj


def to_qdrant(vec: dict) -> dict:
    items = sorted(vec.items())
    return {"indices": [i for i, _ in items], "values": [v for _, v in items]}