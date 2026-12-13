"""Small immutable domain records shared by M1 services and tests."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Encounter:
    encounter_id: str
    patient_ref: str
    encounter_type: str
    admitted_at: datetime
    discharged_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.encounter_id or not self.patient_ref:
            raise ValueError("encounter_id and patient_ref are required")
        if self.discharged_at is not None and self.discharged_at < self.admitted_at:
            raise ValueError("discharged_at cannot precede admitted_at")


@dataclass(frozen=True, slots=True)
class ConceptSpan:
    note_id: str
    start_offset: int
    end_offset: int
    surface_text: str
    concept_type: str

    def __post_init__(self) -> None:
        if self.start_offset < 0 or self.end_offset <= self.start_offset:
            raise ValueError("span offsets must satisfy 0 <= start_offset < end_offset")
        if len(self.surface_text) != self.end_offset - self.start_offset:
            raise ValueError("surface_text length must match the half-open span width")


@dataclass(frozen=True, slots=True)
class CodeSuggestion:
    span_id: str
    code_set_id: str
    code: str
    confidence: float
    rank: int

    def __post_init__(self) -> None:
        if not self.span_id or not self.code_set_id or not self.code:
            raise ValueError("span_id, code_set_id and code are required")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")