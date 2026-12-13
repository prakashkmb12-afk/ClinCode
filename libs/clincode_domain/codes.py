"""Pure ICD-10-CM/CPT structural checks and M1 coding-rule examples.

This is not a complete coding rule engine. Never use suffix heuristics or demo
relations as authoritative billing policy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

ICD10CM_PATTERN = re.compile(r"^[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?$", re.ASCII)
CPT_PATTERN = re.compile(r"^(?:[0-9]{5}|[0-9]{4}[A-Z])$", re.ASCII)
UNSPECIFIED_SUFFIXES = (".9", ".90", ".99")


class InvalidCode(ValueError):
    """Raised when a code string cannot be normalized safely."""


@dataclass(frozen=True, slots=True)
class Code:
    code: str
    description: str
    is_billable: bool = True
    is_manifestation: bool = False
    requires_laterality: bool = False
    is_unspecified: bool = False  # optional release metadata; prefer this to suffix heuristics


@dataclass(frozen=True, slots=True)
class Finding:
    rule_code: str
    severity: Literal["info", "warning", "error"]
    message: str
    involved: tuple[str, ...] = ()


def normalise(code: str) -> str:
    """Trim outer whitespace and uppercase; reject empty or embedded whitespace."""
    if not isinstance(code, str):
        raise InvalidCode("code must be a string")
    cleaned = code.strip().upper()
    if not cleaned:
        raise InvalidCode("empty code")
    if any(char.isspace() for char in cleaned):
        raise InvalidCode("embedded whitespace is not allowed")
    return cleaned


def is_valid_icd10cm(code: str) -> bool:
    try:
        return ICD10CM_PATTERN.fullmatch(normalise(code)) is not None
    except InvalidCode:
        return False


def is_valid_cpt(code: str) -> bool:
    try:
        return CPT_PATTERN.fullmatch(normalise(code)) is not None
    except InvalidCode:
        return False


def chapter_letter(code: str) -> str:
    normalized = normalise(code)
    if not is_valid_icd10cm(normalized):
        raise InvalidCode(f"not a well-formed ICD-10-CM code: {normalized}")
    return normalized[0]


def is_unspecified(code: str) -> bool:
    """M1 heuristic only; authoritative status belongs in terminology metadata."""
    normalized = normalise(code)
    return "." in normalized and normalized.endswith(UNSPECIFIED_SUFFIXES)


@dataclass
class RuleSet:
    max_unspecified_ratio: float = 0.25
    excludes1: set[frozenset[str]] = field(default_factory=set)
    manifestation_codes: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_unspecified_ratio <= 1.0:
            raise ValueError("max_unspecified_ratio must be between 0 and 1")
        normalized_pairs: set[frozenset[str]] = set()
        for pair in self.excludes1:
            if len(pair) != 2:
                raise ValueError("each Excludes1 relation must contain exactly two codes")
            normalized_pairs.add(frozenset(normalise(code) for code in pair))
        self.excludes1 = normalized_pairs
        self.manifestation_codes = {normalise(code) for code in self.manifestation_codes}

    def validate_set(self, codes: list[Code], principal: str | None) -> list[Finding]:
        findings: list[Finding] = []
        valid: list[tuple[Code, str]] = []

        for item in codes:
            try:
                value = normalise(item.code)
            except InvalidCode:
                findings.append(
                    Finding("STRUCT_INVALID", "error", f"{item.code!r} is not a valid code string")
                )
                continue
            if not is_valid_icd10cm(value):
                findings.append(
                    Finding(
                        "STRUCT_INVALID",
                        "error",
                        f"{value} is not a well-formed ICD-10-CM code",
                        (value,),
                    )
                )
                continue
            valid.append((item, value))
            if not item.is_billable:
                findings.append(
                    Finding(
                        "NOT_BILLABLE",
                        "error",
                        f"{value} is a header/non-billable code and cannot be reported",
                        (value,),
                    )
                )

        values = [value for _, value in valid]
        unique_values = sorted(set(values))
        for index, first in enumerate(unique_values):
            for second in unique_values[index + 1 :]:
                if frozenset((first, second)) in self.excludes1:
                    findings.append(
                        Finding(
                            "EXCLUDES1",
                            "error",
                            f"{first} and {second} are configured as an Excludes1 pair",
                            (first, second),
                        )
                    )

        if principal is None:
            findings.append(
                Finding("NO_PRINCIPAL", "error", "Encounter has no principal diagnosis")
            )
        else:
            try:
                principal_value = normalise(principal)
            except InvalidCode:
                principal_value = ""
            if not principal_value or not is_valid_icd10cm(principal_value):
                findings.append(
                    Finding(
                        "PRINCIPAL_INVALID",
                        "error",
                        "Principal diagnosis is not a well-formed ICD-10-CM code",
                    )
                )
            elif principal_value not in values:
                findings.append(
                    Finding(
                        "PRINCIPAL_NOT_IN_SET",
                        "error",
                        f"Principal {principal_value} is not among the reported codes",
                        (principal_value,),
                    )
                )
            elif principal_value in self.manifestation_codes or any(
                value == principal_value and item.is_manifestation for item, value in valid
            ):
                findings.append(
                    Finding(
                        "MANIFESTATION_PRINCIPAL",
                        "error",
                        f"{principal_value} is marked as a manifestation code and cannot be principal",
                        (principal_value,),
                    )
                )

        for item, value in valid:
            if item.requires_laterality and (item.is_unspecified or is_unspecified(value)):
                findings.append(
                    Finding(
                        "LATERALITY_UNSPECIFIED",
                        "warning",
                        f"{value} requires laterality but matches the M1 unspecified heuristic",
                        (value,),
                    )
                )

        if values:
            ratio = sum(is_unspecified(value) for value in values) / len(values)
            if ratio > self.max_unspecified_ratio:
                findings.append(
                    Finding(
                        "UNSPECIFIED_RATIO",
                        "warning",
                        f"{ratio:.0%} of codes match the M1 unspecified heuristic",
                    )
                )

        return findings


def sequence(codes: list[Code], principal: str) -> list[str]:
    """Return principal first, then the other codes in stable input order."""
    principal_value = normalise(principal)
    values = [normalise(item.code) for item in codes]
    if principal_value not in values:
        raise ValueError("principal must be present in codes")
    return [principal_value] + [value for value in values if value != principal_value]