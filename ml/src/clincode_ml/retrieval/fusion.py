"""Reciprocal Rank Fusion and the retrieval metrics.

RRF is used instead of score addition because the dense cosine similarity and the
BM25 weight are on incomparable scales - any weighted sum of them needs a constant
that has to be retuned every time either side changes. RRF only uses rank.
"""
from __future__ import annotations

RRF_K = 60


def rrf(
    ranked_lists: dict, k: int = RRF_K, weights: dict | None = None
) -> list[tuple]:
    """ranked_lists: {source: [code, ... best first]}. Returns [(code, score), ...]
    best first. A code found by both sources outranks one found only by a single
    source even when that single source ranked it first - which is the whole point
    of running two retrievers.
    """
    weights = weights or {}
    scores: dict[str, float] = {}
    for source, codes in ranked_lists.items():
        w = weights.get(source, 1.0)
        for rank, code in enumerate(codes):
            scores[code] = scores.get(code, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def recall_at_k(gold: list[str], ranked: list[str], k: int = 5) -> float:
    """Fraction of gold codes present in the top k. With one gold code per mention
    this is 1 or 0 - the mean over mentions is the number the gate reads.
    """
    if not gold:
        return 0.0
    top = set(ranked[:k])
    return len([g for g in gold if g in top]) / len(gold)


def mrr(gold: list[str], ranked: list[str]) -> float:
    gold_set = set(gold)
    for i, code in enumerate(ranked):
        if code in gold_set:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(pairs, k: int = 5) -> dict:
    """pairs: [(gold_codes, ranked_codes)]. Reports recall at 1, 5 and 20 together,
    because recall@20 is what the reranker can still fix and recall@5 is what the
    coder actually sees.
    """
    if not pairs:
        return {"n": 0}
    out = {"n": len(pairs)}
    for kk in (1, k, 20):
        out[f"recall_at_{kk}"] = sum(
            recall_at_k(g, r, kk) for g, r in pairs
        ) / len(pairs)
    out["mrr"] = sum(mrr(g, r) for g, r in pairs) / len(pairs)
    return out