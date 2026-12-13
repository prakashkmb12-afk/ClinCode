from datetime import datetime

import pytest

from libs.clincode_domain.codes import Code, RuleSet, sequence
from libs.clincode_domain.models import CodeSuggestion, ConceptSpan, Encounter


def test_excludes1_pair_is_an_error() -> None:
    rules = RuleSet(excludes1={frozenset(("E11.9", "E11.22"))})
    findings = rules.validate_set(
        [Code("E11.9", "sample"), Code("E11.22", "sample")], principal="E11.9"
    )
    assert any(item.rule_code == "EXCLUDES1" and item.severity == "error" for item in findings)


def test_missing_principal_is_an_error() -> None:
    findings = RuleSet().validate_set([Code("I10", "hypertension")], principal=None)
    assert any(item.rule_code == "NO_PRINCIPAL" for item in findings)


def test_principal_must_be_in_code_set() -> None:
    findings = RuleSet().validate_set([Code("I10", "hypertension")], principal="J18.9")
    assert any(item.rule_code == "PRINCIPAL_NOT_IN_SET" for item in findings)


def test_manifestation_code_cannot_be_principal() -> None:
    rules = RuleSet(manifestation_codes={"R65.21"})
    findings = rules.validate_set(
        [Code("A41.9", "sepsis"), Code("R65.21", "severe sepsis")], principal="R65.21"
    )
    assert any(item.rule_code == "MANIFESTATION_PRINCIPAL" for item in findings)


def test_laterality_warning_uses_demo_heuristic_only() -> None:
    rule = RuleSet()
    unspecified = [
        Code("S72.009A", "unspecified side", requires_laterality=True, is_unspecified=True)
    ]
    assert any(
        item.rule_code == "LATERALITY_UNSPECIFIED"
        for item in rule.validate_set(unspecified, "S72.009A")
    )
    specific = [Code("S72.001A", "right side", requires_laterality=True)]
    assert not any(
        item.rule_code == "LATERALITY_UNSPECIFIED"
        for item in rule.validate_set(specific, "S72.001A")
    )


def test_non_billable_header_code_is_an_error() -> None:
    findings = RuleSet().validate_set(
        [Code("N18.30", "sample", is_billable=False)], principal="N18.30"
    )
    assert any(item.rule_code == "NOT_BILLABLE" for item in findings)


def test_sequence_puts_principal_first_and_preserves_rest() -> None:
    codes = [Code("I10", "hypertension"), Code("J18.9", "pneumonia"), Code("E11.9", "diabetes")]
    assert sequence(codes, "J18.9") == ["J18.9", "I10", "E11.9"]


def test_sequence_rejects_principal_not_in_set() -> None:
    with pytest.raises(ValueError):
        sequence([Code("I10", "hypertension")], "J18.9")


def test_models_enforce_offset_and_confidence_invariants() -> None:
    span = ConceptSpan("note-1", 3, 8, "heart", "diagnosis")
    assert span.end_offset - span.start_offset == len(span.surface_text)
    with pytest.raises(ValueError):
        ConceptSpan("note-1", 3, 8, "heart failure", "diagnosis")
    with pytest.raises(ValueError):
        CodeSuggestion("span-1", "ICD10CM-FY2026", "I10", 1.5, 1)
    with pytest.raises(ValueError):
        Encounter("enc-1", "patient-1", "inpatient", datetime(2026, 1, 2), datetime(2026, 1, 1))