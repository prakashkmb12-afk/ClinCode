"""Hard-negative mining: the single biggest quality lever in this milestone.

A reranker trained on random negatives learns "is this about diabetes?" - which
retrieval already answered. A reranker trained on SIBLING negatives has to learn
E11.21 versus E11.22, which is the distinction a coder is actually paid for.
"""
from __future__ import annotations

import random
from .hierarchy import Hierarchy, category, normalise


def mine(
    gold_code: str,
    hierarchy: Hierarchy,
    retrieved: list[str] | None = None,
    n_siblings: int = 4,
    n_retrieved: int = 4,
    seed: int = 0,
) -> list[str]:
    """Negatives for one (mention, gold) pair, in descending order of hardness:
      1. billable siblings - differ from the gold only in specificity,
      2. other billable codes in the same 3-character category,
      3. codes the retriever actually returned above or near the gold - the mistakes
         the deployed system makes, rather than the ones we imagine it makes.
    """
    rng = random.Random(f"{seed}:{gold_code}")
    gold = normalise(gold_code)
    out: list[str] = []

    siblings = [c for c in hierarchy.siblings(gold) if hierarchy.is_billable(c)]
    rng.shuffle(siblings)
    out += siblings[:n_siblings]

    if len(out) < n_siblings:
        cousins = [
            c
            for c in hierarchy.billable_leaves(category(gold))
            if c != gold and c not in out
        ]
        rng.shuffle(cousins)
        out += cousins[: n_siblings - len(out)]

    for code in retrieved or []:
        c = normalise(code)
        if c != gold and c not in out and hierarchy.get(c):
            out.append(c)
        if len(out) >= n_siblings + n_retrieved:
            break
    return out


def build_pairs(
    gold_pairs, hierarchy: Hierarchy, retrieved_by_mention=None, seed: int = 0
) -> list[dict]:
    """gold_pairs: [{'mention', 'section', 'code'}] -> cross-encoder training rows
    [{'mention', 'code', 'text', 'label'}] with one positive and k hard negatives.

    The reranker sees the SAME text the index holds, built by the same function, so
    a change to index_text cannot silently desynchronise training from serving.
    """
    from ..data.prepare_icd10 import index_text

    rows = []
    for pair in gold_pairs:
        gold = normalise(pair["code"])
        record = hierarchy.get(gold)
        if record is None:
            continue
        mention = f"{pair.get('section', 'unknown')}: {pair['mention']}"
        rows.append(
            {
                "mention": mention,
                "code": gold,
                "text": index_text(record),
                "label": 1,
            }
        )
        for neg in mine(
            gold,
            hierarchy,
            (retrieved_by_mention or {}).get(pair["mention"]),
            seed=seed,
        ):
            neg_rec = hierarchy.get(neg)
            if neg_rec:
                rows.append(
                    {
                        "mention": mention,
                        "code": neg,
                        "text": index_text(neg_rec),
                        "label": 0,
                    }
                )
    return rows