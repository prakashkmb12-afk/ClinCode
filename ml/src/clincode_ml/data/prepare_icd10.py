"""DVC stage: the official ICD-10-CM tables -> index-ready records (FR-9).

Two public CMS files, both free and both required:
  icd10cm-order-<year>.txt   fixed-width: code, billable flag, short and long title
  icd10cm-tabular-<year>.xml chapter / block structure, inclusion terms, Excludes1

The order file alone is not enough - it has no Excludes1 and no chapter, and
Excludes1 is the rule that makes this a coding system rather than a search box.

python -m clincode_ml.data.prepare_icd10 --raw data/raw/icd10cm --out data/processed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import xml.etree.ElementTree as ET

from ..retrieval.hierarchy import normalise


def parse_order_file(path: pathlib.Path) -> dict:
    """Columns are fixed-width (CMS layout): 1-5 order number, 7-13 code,
    15 billable flag, 17-76 short description, 78+ long description.
    """
    out = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        if len(line) < 16:
            continue
        code = normalise(line[6:13].strip())
        out[code] = {
            "code": code,
            "billable": line[14] == "1",
            "short_description": line[16:76].strip(),
            "description": line[77:].strip() or line[16:76].strip(),
        }
    return out


def parse_tabular(path: pathlib.Path) -> dict:
    """Walks chapter -> section -> diag -> diag..., carrying chapter and block down
    the tree and collecting inclusion terms and Excludes1 notes per code.
    """
    root = ET.parse(path).getroot()
    out: dict[str, dict] = {}

    def notes(node, tag):
        return [
            t.text.strip()
            for n in node.findall(tag)
            for t in n.findall("note")
            if t.text
        ]

    def walk(node, chapter, block, inherited_ex1):
        for diag in node.findall("diag"):
            name = (diag.findtext("name") or "").strip()
            if not name:
                continue
            code = normalise(name)
            ex1 = inherited_ex1 + notes(diag, "excludes1")
            out[code] = {
                "code": code,
                "tabular_description": (diag.findtext("desc") or "").strip(),
                "chapter": chapter,
                "block": block,
                "inclusion_terms": [
                    t.text.strip()
                    for t in diag.findall("inclusionTerm/note")
                    if t.text
                ],
                "synonyms": [
                    t.text.strip()
                    for t in diag.findall("includes/note")
                    if t.text
                ],
                "excludes1_text": ex1,
            }
            walk(diag, chapter, block, ex1)

    for chapter in root.findall("chapter"):
        chapter_name = (chapter.findtext("desc") or "").strip()
        for section in chapter.findall("section"):
            block = section.get("id") or (section.findtext("desc") or "").strip()
            walk(section, chapter_name, block, notes(section, "excludes1"))
    return out


CODE_IN_NOTE = re.compile(r"\(?([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)")


def codes_in(note: str) -> list[str]:
    """Excludes1 notes read 'type 1 diabetes mellitus (E10.-)'. The trailing dash
    means the whole subtree, which Hierarchy.conflicts already handles through
    inheritance, so the category code is what gets stored.
    """
    return [normalise(m) for m in CODE_IN_NOTE.findall(note or "")]


def merge(order: dict, tabular: dict) -> list[dict]:
    records = []
    for code, rec in order.items():
        tab = tabular.get(code, {})
        ex1 = sorted(
            {c for note in tab.get("excludes1_text", ()) for c in codes_in(note)} - {code}
        )
        records.append(
            {
                "code": code,
                "description": rec["description"],
                "short_description": rec["short_description"],
                "billable": rec["billable"],
                "chapter": tab.get("chapter", ""),
                "block": tab.get("block", ""),
                "category": code[:3],
                "synonyms": tab.get("synonyms", []) + tab.get("inclusion_terms", []),
                "excludes1": ex1,
                "excludes1_text": tab.get("excludes1_text", []),
            }
        )
    return sorted(records, key=lambda r: r["code"])


def index_text(record: dict) -> str:
    """What gets embedded and BM25-indexed. Synonyms and inclusion terms matter far
    more than the official title: a note says 'CHF', the title says 'Heart failure,
    unspecified', and the inclusion terms are what connect them.
    """
    parts = [record["description"], *record.get("synonyms", [])]
    if record.get("block"):
        parts.append(record["block"])
    return ". ".join(p for p in parts if p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/icd10cm")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    order_files = [f for f in sorted(raw.glob("icd10cm*order*.txt")) if "addenda" not in f.name.lower()]
    tab_files = [f for f in sorted(raw.glob("icd10cm*tabular*.xml")) if "addenda" not in f.name.lower()]
    if not order_files or not tab_files:
        raise SystemExit(
            f"need icd10cm-order-*.txt and icd10cm-tabular-*.xml in {raw} "
            f"(free download from the CMS ICD-10-CM files page)"
        )
    records = merge(parse_order_file(order_files[-1]), parse_tabular(tab_files[-1]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "icd10_codes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    billable = sum(r["billable"] for r in records)
    with_ex1 = sum(bool(r["excludes1"]) for r in records)
    (out / "icd10_meta.json").write_text(
        json.dumps(
            {
                "codes": len(records),
                "billable": billable,
                "with_excludes1": with_ex1,
                "order_file": order_files[-1].name,
                "tabular_file": tab_files[-1].name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"{len(records)} codes ({billable} billable, {with_ex1} with Excludes1) "
        f"-> {out / 'icd10_codes.jsonl'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())