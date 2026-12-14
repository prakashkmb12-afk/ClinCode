"""Fusion, BM25 vectors, hard negatives and the gold-set validator. Nothing here
needs Qdrant, a GPU or a network - which is the point: the parts of retrieval that
can be wrong silently are all pure functions.
"""
import pytest
from clincode_ml.evaluation.gold_pairs import report, validate
from clincode_ml.retrieval import sparse
from clincode_ml.retrieval.fusion import evaluate, mrr, recall_at_k, rrf
from clincode_ml.retrieval.hard_negatives import build_pairs, mine
from clincode_ml.retrieval.hierarchy import Hierarchy
from clincode_ml.retrieval.query import build_query

RECORDS = [
    {
        "code": "E11",
        "description": "Type 2 diabetes mellitus",
        "billable": False,
        "excludes1": [],
        "synonyms": [],
    },
    {
        "code": "E11.21",
        "description": "Type 2 diabetes with diabetic nephropathy",
        "billable": True,
        "excludes1": [],
        "synonyms": ["diabetic nephropathy"],
    },
    {
        "code": "E11.22",
        "description": "Type 2 diabetes with diabetic CKD",
        "billable": True,
        "excludes1": [],
        "synonyms": [],
    },
    {
        "code": "E11.9",
        "description": "Type 2 diabetes without complications",
        "billable": True,
        "excludes1": [],
        "synonyms": [],
    },
]


@pytest.fixture()
def h():
    return Hierarchy.from_records(RECORDS)


def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf({"dense": ["A", "B", "C"], "bm25": ["C", "B", "D"]})
    codes = [c for c, _ in fused]
    scores = dict(fused)
    # B and C were found by BOTH retrievers; A and D by only one. Agreement wins,
    # even though A was ranked first by the dense side.
    assert set(codes[:2]) == {"B", "C"}
    assert codes[2:] == ["A", "D"]
    assert scores["B"] > scores["A"] and scores["C"] > scores["A"]


def test_rrf_is_deterministic_on_ties():
    a = rrf({"x": ["A", "B"], "y": ["B", "A"]})
    assert a == rrf({"x": ["A", "B"], "y": ["B", "A"]})
    assert [c for c, _ in a] == ["A", "B"]  # tie broken by code, not by dict order


def test_recall_and_mrr():
    assert recall_at_k(["E11.21"], ["E11.9", "E11.21", "E11.22"], 5) == 1.0
    assert recall_at_k(["E11.21"], ["E11.9", "E11.22"], 5) == 0.0
    assert recall_at_k(["E11.21"], ["E11.9", "E11.21"], 1) == 0.0
    assert mrr(["E11.21"], ["E11.9", "E11.21"]) == pytest.approx(0.5)
    assert mrr(["E11.21"], ["E11.9"]) == 0.0
    m = evaluate([(["A"], ["A", "B"]), (["C"], ["B", "A"])])
    assert m["n"] == 2 and m["recall_at_1"] == 0.5 and m["recall_at_5"] == 0.5


def test_bm25_index_and_query_vectors_use_the_same_vocabulary():
    docs = [
        "type 2 diabetes with diabetic nephropathy",
        "type 2 diabetes without complications",
        "essential hypertension",
    ]
    bm = sparse.Bm25().fit(docs)
    dv = bm.document_vector(docs[0])
    qv = bm.query_vector("diabetic nephropathy")
    assert set(qv) & set(dv)
    # a term in every document carries less weight than a rare one
    assert bm.idf("diabetes") < bm.idf("nephropathy")
    q = sparse.to_qdrant(qv)
    assert len(q["indices"]) == len(q["values"]) == len(qv)
    assert q["indices"] == sorted(q["indices"])
    assert sparse.Bm25.load(bm.state()).idf("nephropathy") == bm.idf("nephropathy")


def test_query_includes_the_expansion_and_the_section():
    q = build_query("MS", section="medications", normalized_text="morphine sulfate")
    assert "morphine sulfate" in q and "MS" in q and "medications" in q
    assert build_query("chest pain", section="unknown") == "chest pain"


def test_hard_negatives_are_siblings_first(h):
    negs = mine("E11.21", h, retrieved=["E11.9", "E11.21"], n_siblings=2)
    assert "E11.22" in negs
    assert "E11.21" not in negs  # never the gold code itself
    assert "E11" not in negs  # never a non-billable header
    assert "E11.9" in negs  # the retriever's own mistake


def test_build_pairs_emits_one_positive_and_k_negatives(h):
    rows = build_pairs(
        [
            {
                "mention": "diabetic nephropathy",
                "section": "assessment",
                "code": "E11.21",
            }
        ],
        h,
    )
    assert sum(r["label"] for r in rows) == 1
    assert len(rows) > 1
    assert all(r["mention"].startswith("assessment: ") for r in rows)
    positive = next(r for r in rows if r["label"] == 1)
    assert "diabetic nephropathy" in positive["text"]  # synonyms are indexed


def test_gold_validator_catches_the_four_things_that_ruin_an_eval(h):
    good = [
        {"document_id": f"d{i}", "start": 0, "end": 5, "mention": "x", "code": "E11.21"}
        for i in range(200)
    ]
    problems = validate(good, h)
    assert any("letters represented" in p for p in problems)  # too narrow

    bad = [
        {"document_id": "d1", "start": 0, "end": 5, "mention": "", "code": "ZZZ"},
        {"document_id": "d1", "start": 0, "end": 5, "mention": "x", "code": "E11"},
    ]
    problems = validate(bad, h)
    assert any("not a well-formed" in p for p in problems)
    assert any("duplicate mention" in p for p in problems)
    assert any("empty mention" in p for p in problems)
    assert any("not billable" in p for p in problems)
    assert report(good)["pairs"] == 200 and report(good)["distinct_codes"] == 1