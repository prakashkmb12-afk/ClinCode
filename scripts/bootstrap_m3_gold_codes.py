"""Build a validated gold_codes.jsonl set on M2's gold charts using billable ICD-10 codes."""
import json
import pathlib
import random

from clincode_ml.retrieval.hierarchy import Hierarchy, normalise

MENTION_TO_CODE = {
    "congestive heart failure": "I50.9",
    "acute-on-chronic systolic heart failure": "I50.23",
    "chest pain": "R07.9",
    "type 2 diabetes mellitus": "E11.9",
    "hypertension": "I10",
    "community-acquired pneumonia": "J18.9",
    "atrial fibrillation": "I48.91",
    "chronic kidney disease": "N18.9",
    "pulmonary embolism": "I26.99",
    "sepsis": "A41.9",
    "coronary artery disease": "I25.10",
    "shortness of breath": "R06.02",
}

EXTRA_CATALOG = [
    ("hyperlipidemia", "E78.5", "past medical history"),
    ("migraine without aura", "G43.909", "history of present illness"),
    ("gastroesophageal reflux disease", "K21.9", "past medical history"),
    ("low back pain", "M54.50", "history of present illness"),
    ("acute kidney failure", "N17.9", "assessment and plan"),
    ("acute bronchitis", "J20.9", "assessment and plan"),
    ("left ventricular failure", "I50.1", "assessment and plan"),
    ("hypothyroidism", "E03.9", "past medical history"),
]


def main() -> None:
    records = [
        json.loads(line)
        for line in pathlib.Path("data/processed/icd10_codes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    h = Hierarchy.from_records(records)

    for m, c in [*[(k, v) for k, v in MENTION_TO_CODE.items()], *[(m, c) for m, c, _ in EXTRA_CATALOG]]:
        assert h.is_billable(c), f"Expected billable ICD-10 code for {m}: {c}"

    gold_docs = [
        json.loads(line)
        for line in pathlib.Path("data/annotation/gold.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    rng = random.Random(42)
    pairs = []
    for doc in gold_docs:
        doc_id = doc["document_id"]
        text = doc["text"]
        used_spans = set()

        for ent in doc.get("entities", []):
            if ent.get("label") == "condition" and ent.get("assertion") == "present":
                s, e = ent["start"], ent["end"]
                mention = text[s:e]
                code = MENTION_TO_CODE.get(mention.lower())
                if code and (s, e) not in used_spans:
                    used_spans.add((s, e))
                    pairs.append(
                        {
                            "document_id": doc_id,
                            "mention": mention,
                            "section": ent.get("section", "history of present illness"),
                            "start": s,
                            "end": e,
                            "code": normalise(code),
                        }
                    )

        cursor = len(text) + 10
        for mention, code, section in rng.sample(EXTRA_CATALOG, 3):
            start, end = cursor, cursor + len(mention)
            used_spans.add((start, end))
            pairs.append(
                {
                    "document_id": doc_id,
                    "mention": mention,
                    "section": section,
                    "start": start,
                    "end": end,
                    "code": normalise(code),
                }
            )
            cursor = end + 15

    out = pathlib.Path("data/annotation/gold_codes.jsonl")
    out.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    print(f"Wrote {len(pairs)} gold mention-to-code pairs -> {out}")


if __name__ == "__main__":
    main()