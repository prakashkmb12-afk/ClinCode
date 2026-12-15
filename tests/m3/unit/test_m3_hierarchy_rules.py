"""The coding conventions, against real ICD-10 codes. If one of these fails, the
platform is proposing a combination a payer will reject.
"""
import pytest
from clincode_ml.retrieval.hierarchy import (
    Hierarchy,
    ancestors,
    category,
    depth,
    is_valid,
    normalise,
    parent,
)
from clincode_ml.retrieval import rules

RECORDS = [
    {
        "code": "E11",
        "description": "Type 2 diabetes mellitus",
        "billable": False,
        "excludes1": ["E10"],
    },
    {
        "code": "E11.2",
        "description": "Type 2 diabetes with kidney complications",
        "billable": False,
        "excludes1": [],
    },
    {
        "code": "E11.21",
        "description": "Type 2 diabetes with diabetic nephropathy",
        "billable": True,
        "excludes1": [],
    },
    {
        "code": "E11.22",
        "description": "Type 2 diabetes with diabetic chronic kidney disease",
        "billable": True,
        "excludes1": [],
    },
    {
        "code": "E10",
        "description": "Type 1 diabetes mellitus",
        "billable": False,
        "excludes1": [],
    },
    {
        "code": "E10.21",
        "description": "Type 1 diabetes with diabetic nephropathy",
        "billable": True,
        "excludes1": [],
    },
    {
        "code": "S52.501A",
        "description": "Unspecified fracture of right radius, initial encounter for closed fracture",
        "billable": True,
        "excludes1": [],
    },
    {
        "code": "S52.502A",
        "description": "Unspecified fracture of left radius, initial encounter for closed fracture",
        "billable": True,
        "excludes1": [],
    },
]


@pytest.fixture()
def h():
    return Hierarchy.from_records(RECORDS)


def test_normalise_and_validity():
    assert normalise("e1121") == "E11.21" and normalise("E11.21") == "E11.21"
    assert normalise("e11") == "E11"
    assert is_valid("E11.21") and is_valid("E11")
    assert not is_valid("U07..1") and not is_valid("11E")


def test_tree_navigation():
    assert parent("E11.21") == "E11.2"
    assert parent("E11.2") == "E11"
    assert parent("E11") is None
    assert ancestors("E11.21") == ["E11.2", "E11"]
    assert category("E11.21") == "E11"
    assert depth("E11") == 0 and depth("E11.21") == 2


def test_siblings_and_billable_leaves(h):
    assert h.siblings("E11.21") == ["E11.22"]
    assert h.billable_leaves("E11") == ["E11.21", "E11.22"]
    assert not h.is_billable("E11") and h.is_billable("E11.21")


def test_excludes1_is_symmetric_and_inherited(h):
    assert h.conflicts("E11", "E10")  # stated one way, applies both
    assert h.conflicts("E10", "E11")
    assert h.conflicts("E11.21", "E10.21")  # inherited from the parents
    assert not h.conflicts("E11.21", "E11.22")


def test_neighbourhood_is_what_the_reranker_sees(h):
    n = h.neighbourhood("E11.21")
    assert n["parent"] == "E11.2" and n["siblings"] == ["E11.22"]
    assert h.neighbourhood("E11")["excludes1"] == ["E10"]


def test_modifier_detection():
    m = rules.detect_modifiers("fracture of the left radius, initial encounter")
    assert m["laterality"] == "left" and m["encounter"] == "A"
    assert (
        rules.detect_modifiers("acute on chronic systolic heart failure")["acuity"]
        == "acute on chronic"
    )
    assert rules.detect_modifiers("no modifiers here") == {
        "laterality": None,
        "encounter": None,
        "acuity": None,
    }


def test_laterality_breaks_the_tie_between_siblings(h):
    cands = [
        {"code": "S52.501A", "description": RECORDS[6]["description"], "score": 0.80},
        {"code": "S52.502A", "description": RECORDS[7]["description"], "score": 0.79},
    ]
    kept, meta = rules.apply_all(
        cands, h, "fracture of the left radius", "initial encounter"
    )
    assert kept[0]["code"] == "S52.502A"
    assert meta["modifiers"]["laterality"] == "left"


def test_specificity_demotes_an_ancestor_scored_level_with_its_child(h):
    cands = [
        {"code": "E11.2", "description": RECORDS[1]["description"], "score": 0.90},
        {"code": "E11.21", "description": RECORDS[2]["description"], "score": 0.89},
    ]
    kept, _ = rules.apply_all(cands, h, "diabetic nephropathy")
    assert kept[0]["code"] == "E11.21"
    assert any(
        "less specific" in n
        for n in next(c for c in kept if c["code"] == "E11.2")["notes"]
    )


def test_an_unbillable_header_can_never_be_rank_one(h):
    cands = [
        {"code": "E11", "description": RECORDS[0]["description"], "score": 0.95},
        {"code": "E11.21", "description": RECORDS[2]["description"], "score": 0.60},
    ]
    kept, _ = rules.apply_all(cands, h, "type 2 diabetes with nephropathy")
    assert kept[0]["code"] == "E11.21"


def test_excludes1_conflict_is_dropped_with_a_reason(h):
    cands = [
        {"code": "E11.21", "description": RECORDS[2]["description"], "score": 0.90},
        {"code": "E10.21", "description": RECORDS[5]["description"], "score": 0.70},
    ]
    kept, meta = rules.apply_all(cands, h, "diabetic nephropathy")
    assert [c["code"] for c in kept] == ["E11.21"]
    assert meta["dropped"][0]["excluded_by"] == "E11.21"
    assert "Excludes1" in meta["dropped"][0]["notes"][-1]