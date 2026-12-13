"""Load approved normalized ICD-10-CM and HCPCS CSV files into PostgreSQL."""
from __future__ import annotations

import csv
import os
import sys
from datetime import date
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

SOURCES = (
    ("ICD10CM-FY2026", "ICD10CM", 2026, date(2025, 10, 1), ROOT / "data/raw/terminology/icd10cm_fy2026.csv"),
    ("HCPCS-2026", "HCPCS", 2026, date(2026, 1, 1), ROOT / "data/raw/terminology/hcpcs_2026.csv"),
)
REQUIRED_COLUMNS = {"code", "short_desc"}


def truth(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}


def main() -> int:
    files = [source for source in SOURCES if source[4].is_file()]
    if not files:
        print("No normalized CSV found. Stage approved CSVs under data/raw/terminology/.")
        return 0

    inserted = 0
    connection_args = {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "dbname": os.getenv("DB_NAME", "clincode"),
        "user": os.getenv("DB_USER", "clincode"),
        "password": os.getenv("DB_PASS", "clincode_dev_2026"),
    }

    with psycopg.connect(**connection_args) as conn:
        with conn.cursor() as cur:
            for code_set_id, system, year, effective_from, path in files:
                cur.execute(
                    """INSERT INTO code_sets (code_set_id, system, release_year, effective_from)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (code_set_id) DO UPDATE SET
                           system = EXCLUDED.system,
                           release_year = EXCLUDED.release_year,
                           effective_from = EXCLUDED.effective_from""",
                    (code_set_id, system, year, effective_from),
                )
                with path.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
                        raise ValueError(f"{path.name} requires CSV columns {sorted(REQUIRED_COLUMNS)}")
                    for line_no, row in enumerate(reader, start=2):
                        code = (row.get("code") or "").strip().upper()
                        short = (row.get("short_desc") or "").strip()
                        if not code or not short:
                            raise ValueError(f"{path.name}:{line_no}: code and short_desc are required")
                        cur.execute(
                            """INSERT INTO codes
                               (code_set_id, code, short_desc, long_desc, chapter,
                                is_billable, is_manifestation, requires_laterality)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                               ON CONFLICT (code_set_id, code) DO UPDATE SET
                                   short_desc = EXCLUDED.short_desc,
                                   long_desc = EXCLUDED.long_desc,
                                   chapter = EXCLUDED.chapter,
                                   is_billable = EXCLUDED.is_billable,
                                   is_manifestation = EXCLUDED.is_manifestation,
                                   requires_laterality = EXCLUDED.requires_laterality""",
                            (
                                code_set_id,
                                code,
                                short[:120],
                                row.get("long_desc") or None,
                                row.get("chapter") or None,
                                truth(row.get("is_billable"), True),
                                truth(row.get("is_manifestation")),
                                truth(row.get("requires_laterality")),
                            ),
                        )
                        inserted += 1
                print(f"loaded {code_set_id} from {path.relative_to(ROOT)}")

    print(f"terminology rows processed: {inserted}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"terminology load failed: {exc}", file=sys.stderr)
        raise SystemExit(1)