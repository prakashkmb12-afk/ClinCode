"""Generate validated starter train.jsonl and gold.jsonl sets for M2 pipeline verification."""
import json
import pathlib
import random

CONDITIONS = [
    "congestive heart failure",
    "acute-on-chronic systolic heart failure",
    "chest pain",
    "type 2 diabetes mellitus",
    "hypertension",
    "community-acquired pneumonia",
    "atrial fibrillation",
    "chronic kidney disease",
    "pulmonary embolism",
    "sepsis",
    "coronary artery disease",
    "shortness of breath",
]
PROCEDURES = [
    "transthoracic echocardiogram",
    "chest radiograph",
    "electrocardiogram",
    "coronary angiography",
    "computed tomography",
    "blood culture",
]
MEDICATIONS = [
    "metformin",
    "furosemide",
    "lisinopril",
    "atorvastatin",
    "apixaban",
    "metoprolol",
    "ceftriaxone",
    "morphine sulfate",
]
ANATOMY = [
    "left ventricle",
    "right lower lobe",
    "coronary artery",
    "myocardium",
    "aortic valve",
    "pleural space",
]


def build_doc(doc_id: str, rng: random.Random) -> dict:
    c1, c2, c3, c4, c5, c6 = rng.sample(CONDITIONS, 6)
    p1 = rng.choice(PROCEDURES)
    m1, m2 = rng.sample(MEDICATIONS, 2)
    a1 = rng.choice(ANATOMY)

    # Alternate clinical phrasing while keeping exact character boundaries
    segments = [
        ("HISTORY OF PRESENT ILLNESS\nAdmitted with ", None),
        (c1, ("condition", "present", "history of present illness")),
        (" involving the ", None),
        (a1, ("anatomy", "present", "history of present illness")),
        (". Reports ", None),
        (c2, ("condition", "conditional", "history of present illness")),
        (" only on exertion.\n\nPAST MEDICAL HISTORY\nHistory of ", None),
        (c3, ("condition", "historical", "past medical history")),
        (".\n\nREVIEW OF SYSTEMS\nDenies ", None),
        (c4, ("condition", "absent", "review of systems")),
        (".\n\nFAMILY HISTORY\nFamily history of ", None),
        (c5, ("condition", "family", "family history")),
        (".\n\nMEDICATIONS\nContinued ", None),
        (m1, ("medication", "present", "medications")),
        (" and started ", None),
        (m2, ("medication", "present", "medications")),
        (".\n\nASSESSMENT AND PLAN\nOrdered ", None),
        (p1, ("procedure", "present", "assessment and plan")),
        (". Cannot rule out ", None),
        (c6, ("condition", "possible", "assessment and plan")),
        (".", None),
    ]

    parts, entities, cursor = [], [], 0
    for chunk, meta in segments:
        start, end = cursor, cursor + len(chunk)
        parts.append(chunk)
        if meta is not None:
            label, assertion, section = meta
            entities.append(
                {
                    "start": start,
                    "end": end,
                    "label": label,
                    "assertion": assertion,
                    "section": section,
                }
            )
        cursor = end

    return {"document_id": doc_id, "text": "".join(parts), "entities": entities}


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def main() -> None:
    rng = random.Random(42)
    gold = [build_doc(f"gold-{i:04d}", rng) for i in range(1, 61)]
    train = [build_doc(f"train-{i:04d}", rng) for i in range(1, 241)]
    write_jsonl(pathlib.Path("data/annotation/gold.jsonl"), gold)
    write_jsonl(pathlib.Path("data/annotation/train.jsonl"), train)
    print(f"Wrote {len(gold)} gold docs and {len(train)} train docs.")


if __name__ == "__main__":
    main()