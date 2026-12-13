#!/usr/bin/env python
"""Seed ClinCode's versioned demo terminology and synthetic M1 notes."""
from __future__ import annotations

import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "clincode"),
    "user": os.getenv("DB_USER", "clincode"),
    "password": os.getenv("DB_PASS", "clincode_dev_2026"),
}

ICD_SET = "ICD10CM-FY2026"
CPT_SET = "CPT-2026"
BASE_DATE = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)

# Demo descriptions are fixtures. Reconcile against official releases before production use.
ICD_CODES = [
    ("E11.9", "Type 2 diabetes mellitus without complications", "Endocrine", True, False, False),
    ("E11.22", "Type 2 diabetes with diabetic chronic kidney disease", "Endocrine", True, False, False),
    ("I10", "Essential (primary) hypertension", "Circulatory", True, False, False),
    ("I50.32", "Chronic diastolic (congestive) heart failure", "Circulatory", True, False, False),
    ("J18.9", "Pneumonia, unspecified organism", "Respiratory", True, False, False),
    ("J44.1", "COPD with (acute) exacerbation", "Respiratory", True, False, False),
    ("N18.30", "Chronic kidney disease, stage 3 unspecified", "Genitourinary", True, False, False),
    ("S72.001A", "Fracture of unspecified part of neck of right femur, initial encounter", "Injury", True, False, True),
    ("S72.002A", "Fracture of unspecified part of neck of left femur, initial encounter", "Injury", True, False, True),
    ("S72.009A", "Fracture of unspecified part of neck of unspecified femur, initial encounter", "Injury", True, False, True),
    ("A41.9", "Sepsis, unspecified organism", "Infectious", True, False, False),
    ("R65.21", "Severe sepsis with septic shock", "Symptoms", True, True, False),
]

# Illustrative sample rows only. CPT is licensed content.
CPT_CODES = [
    ("99223", "Initial hospital care, high complexity", "E/M"),
    ("99233", "Subsequent hospital care, high complexity", "E/M"),
    ("27130", "Total hip arthroplasty", "Surgery"),
    ("71046", "Radiologic examination, chest, 2 views", "Radiology"),
    ("80053", "Comprehensive metabolic panel", "Pathology"),
    ("93306", "Echocardiography, transthoracic, complete", "Medicine"),
]

# Illustrative demo relations only; not authoritative clinical coding rules.
DEMO_RELATIONS = [
    (ICD_SET, "E11.9", "E11.22", "excludes1"),
    (ICD_SET, "A41.9", "R65.21", "use_additional"),
    (ICD_SET, "N18.30", "E11.22", "code_first"),
]

NOTE_TEMPLATE = (
    "CHIEF COMPLAINT\nShortness of breath for three days.\n\n"
    "HISTORY OF PRESENT ILLNESS\nThe patient is a {age} year old with a known history of "
    "type 2 diabetes mellitus and essential hypertension who presented with progressive "
    "dyspnoea. No chest pain was reported.\n\n"
    "PAST MEDICAL HISTORY\nType 2 diabetes mellitus. Hypertension. Chronic kidney disease stage 3.\n\n"
    "HOSPITAL COURSE\nTreated for community acquired pneumonia with intravenous antibiotics. "
    "Renal function remained stable.\n\n"
    "DISCHARGE DIAGNOSIS\n1. Pneumonia, unspecified organism\n"
    "2. Type 2 diabetes mellitus without complications\n"
    "3. Essential hypertension\n"
)

SECTION_MARKERS = {
    "chief_complaint": "CHIEF COMPLAINT",
    "hpi": "HISTORY OF PRESENT ILLNESS",
    "past_medical": "PAST MEDICAL HISTORY",
    "hospital_course": "HOSPITAL COURSE",
    "discharge_dx": "DISCHARGE DIAGNOSIS",
}


def seed_terminology(cur: psycopg.Cursor) -> None:
    cur.execute(
        """INSERT INTO code_sets (code_set_id, system, release_year, effective_from)
           VALUES (%s, %s, %s, %s) ON CONFLICT (code_set_id) DO NOTHING""",
        (ICD_SET, "ICD10CM", 2026, "2025-10-01"),
    )
    cur.execute(
        """INSERT INTO code_sets (code_set_id, system, release_year, effective_from)
           VALUES (%s, %s, %s, %s) ON CONFLICT (code_set_id) DO NOTHING""",
        (CPT_SET, "CPT", 2026, "2026-01-01"),
    )
    cur.executemany(
        """INSERT INTO codes
           (code_set_id, code, short_desc, long_desc, chapter, is_billable,
            is_manifestation, requires_laterality)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (code_set_id, code) DO NOTHING""",
        [
            (ICD_SET, code, desc[:120], desc, chapter, billable, manifestation, laterality)
            for code, desc, chapter, billable, manifestation, laterality in ICD_CODES
        ],
    )
    cur.executemany(
        """INSERT INTO codes (code_set_id, code, short_desc, long_desc, chapter)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (code_set_id, code) DO NOTHING""",
        [(CPT_SET, code, desc[:120], desc, chapter) for code, desc, chapter in CPT_CODES],
    )
    cur.executemany(
        """INSERT INTO code_relations (code_set_id, code, related_code, relation_type)
           VALUES (%s, %s, %s, %s)
           ON CONFLICT (code_set_id, code, related_code, relation_type) DO NOTHING""",
        DEMO_RELATIONS,
    )


def seed_encounters(cur: psycopg.Cursor, count: int = 25) -> None:
    for index in range(count):
        deid_ref = f"M1-DEMO-PAT-{index:05d}"
        external_ref = f"M1-DEMO-ENC-{index:05d}"
        admitted = BASE_DATE - timedelta(days=10 + index * 3)

        cur.execute(
            """INSERT INTO patients (deid_ref, birth_year, sex)
               VALUES (%s, %s, %s)
               ON CONFLICT (deid_ref) DO UPDATE SET deid_ref = EXCLUDED.deid_ref
               RETURNING patient_id""",
            (deid_ref, random.randint(1940, 1995), random.choice(("M", "F"))),
        )
        patient_id = cur.fetchone()["patient_id"]

        cur.execute(
            """INSERT INTO encounters
               (patient_id, external_ref, encounter_type, admitted_at, discharged_at,
                discharge_disposition, payer)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (external_ref) DO UPDATE SET external_ref = EXCLUDED.external_ref
               RETURNING encounter_id""",
            (
                patient_id,
                external_ref,
                "inpatient" if index % 2 == 0 else "observation",
                admitted,
                admitted + timedelta(days=2 + (index % 8)),
                "home",
                ("Medicare", "Commercial", "Self-pay")[index % 3],
            ),
        )
        encounter_id = cur.fetchone()["encounter_id"]

        body = NOTE_TEMPLATE.format(age=45 + (index % 40))
        authored_at = admitted + timedelta(days=3)

        cur.execute(
            """INSERT INTO clinical_notes (encounter_id, note_type, authored_at, body)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (encounter_id, note_type, authored_at, version) DO NOTHING
               RETURNING note_id""",
            (encounter_id, "discharge_summary", authored_at, body),
        )
        note_row = cur.fetchone()
        if note_row is None:
            cur.execute(
                """SELECT note_id FROM clinical_notes
                   WHERE encounter_id = %s AND note_type = %s AND authored_at = %s AND version = 1""",
                (encounter_id, "discharge_summary", authored_at),
            )
            note_row = cur.fetchone()
        note_id = note_row["note_id"]

        for section_name, marker in SECTION_MARKERS.items():
            start = body.find(marker)
            if start < 0:
                continue
            end = body.find("\n\n", start)
            if end <= start:
                end = len(body)
            cur.execute(
                """INSERT INTO note_sections (note_id, section_name, start_offset, end_offset)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (note_id, section_name) DO NOTHING""",
                (note_id, section_name, start, end),
            )


def main() -> int:
    random.seed(20261213)
    with psycopg.connect(**DB, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            seed_terminology(cur)
            seed_encounters(cur)
            cur.execute(
                """INSERT INTO audit_log (actor, action, resource_type, resource_id, detail)
                   VALUES (%s, %s, %s, %s, %s)""",
                (
                    "seed_script",
                    "SEED",
                    "database",
                    "clincode",
                    Jsonb({"milestone": "M1", "synthetic": True}),
                ),
            )
    print(
        "seed complete: 2 code sets, 18 sample codes, 3 demo-only relations, "
        "25 synthetic encounters with sectioned notes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())