import pytest

from libs.clincode_domain.codes import (
    InvalidCode,
    is_unspecified,
    is_valid_cpt,
    is_valid_icd10cm,
    normalise,
)


@pytest.mark.parametrize("code", ["E11.9", "I10", "I50.32", "S72.001A", "A41.9", "U07.1"])
def test_valid_icd10cm_structure(code: str) -> None:
    assert is_valid_icd10cm(code)


@pytest.mark.parametrize("code", ["11.9", "E1", "E11.", "e11.9.2", "", "I 10"])
def test_invalid_icd10cm_structure(code: str) -> None:
    assert not is_valid_icd10cm(code)


def test_cpt_accepts_five_digits_and_category_ii_shape() -> None:
    assert is_valid_cpt("99223")
    assert is_valid_cpt("0001F")
    assert not is_valid_cpt("9922")


def test_normalise_trims_and_uppercases() -> None:
    assert normalise(" i10 ") == "I10"


def test_normalise_rejects_blank() -> None:
    with pytest.raises(InvalidCode):
        normalise("   ")


def test_unspecified_heuristic_is_not_a_rule_source() -> None:
    assert is_unspecified("J18.9") is True
    assert is_unspecified("I10") is False
    assert is_unspecified("E11.22") is False