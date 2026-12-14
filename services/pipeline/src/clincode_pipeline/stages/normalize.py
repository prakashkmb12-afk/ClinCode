"""Normalization (FR-7) and the coding filter (FR-8). Never changes 'text', 'start' or
'end' (Decision D6): the expanded form goes to 'normalized_text', the UMLS-lite match to
'concept_id'. Concept ids are our own (CC######) - no UMLS content (Decision D7).
"""
import csv
import pathlib
import re

import yaml

from clincode_ml.labels import CODEABLE

RES = pathlib.Path(__file__).resolve().parents[1] / "resources"
_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9]*\b")


class Normalizer:
    def __init__(
        self,
        abbreviations=RES / "abbreviations.yaml",
        concepts=RES / "concepts.csv",
    ):
        spec = yaml.safe_load(pathlib.Path(abbreviations).read_text(encoding="utf-8"))
        self.version = f"abbr-v{spec['version']}"
        self.expand = spec.get("expand", {})
        self.ambiguous = {
            k: {s.lower(): v for s, v in m.items()}
            for k, m in spec.get("ambiguous", {}).items()
        }
        self.index = {}
        with open(concepts, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                synonyms = (row.get("synonyms") or "").split("|")
                for term in (row["preferred_term"], *synonyms):
                    if term.strip():
                        self.index[self._key(term)] = row["concept_id"]

    @staticmethod
    def _key(s: str) -> str:
        return " ".join(re.sub(r"[-/,]", " ", s.lower()).split())

    def normalize(self, text: str, section: str | None) -> dict:
        flags = []

        def repl(m):
            tok = m.group(0)
            if tok in self.expand:
                return self.expand[tok]
            if tok in self.ambiguous:
                meaning = self.ambiguous[tok].get((section or "").lower())
                if meaning:
                    return meaning
                flags.append(f"ambiguous: {tok}")
            return tok

        expanded = _TOKEN.sub(repl, text)
        key = self._key(expanded)
        return {
            "normalized_text": key,
            "concept_id": self.index.get(key),
            "flags": flags,
        }

    def apply(self, entities: list[dict]) -> list[dict]:
        return [{**e, **self.normalize(e["text"], e.get("section"))} for e in entities]


def codeable(entities: list[dict], include_historical: bool = False) -> list[dict]:
    keep = CODEABLE | ({"historical"} if include_historical else set())
    return [e for e in entities if e["assertion"] in keep]
