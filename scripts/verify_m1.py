#!/usr/bin/env python
"""M1 acceptance checks for ClinCode's local development stack."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from minio import Minio

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "clincode"),
    "user": os.getenv("DB_USER", "clincode"),
    "password": os.getenv("DB_PASS", "clincode_dev_2026"),
}

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_BUCKET = os.getenv("MINIO_BUCKET_DOCS", "clinical-documents")

EXPECTED_TABLES = {
    "patients",
    "encounters",
    "clinical_notes",
    "note_sections",
    "code_sets",
    "codes",
    "code_relations",
    "concept_spans",
    "code_suggestions",
    "validation_findings",
    "coder_decisions",
    "encounter_codes",
    "audit_log",
}
EXPECTED_SERVICES = {"postgres", "qdrant", "minio", "redis", "mlflow"}
FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    state = "PASS" if ok else "FAIL"
    suffix = f" - {detail}" if detail else ""
    print(f"{state}  {label}{suffix}")
    if not ok:
        FAILURES.append(label)


def http_status(url: str, timeout: float = 5.0) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200, f"HTTP {response.status}"
    except (OSError, urllib.error.URLError) as exc:
        return False, str(exc)


def check_database() -> None:
    try:
        with psycopg.connect(**DB) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
            )
            found_tables = {row[0] for row in cur.fetchall()}
            missing = sorted(EXPECTED_TABLES - found_tables)
            check(
                "schema: all 13 tables",
                not missing,
                "13/13" if not missing else f"missing {missing}",
            )

            cur.execute("SELECT count(*) FROM codes")
            code_count = cur.fetchone()[0]
            check("terminology: sample rows", code_count >= 18, f"{code_count} code rows")

            cur.execute(
                "SELECT count(*) FROM encounters WHERE external_ref LIKE 'M1-DEMO-ENC-%'"
            )
            encounter_count = cur.fetchone()[0]
            check(
                "seed: synthetic demo encounters",
                encounter_count >= 25,
                f"{encounter_count} encounters",
            )

            cur.execute("SELECT count(*) FROM note_sections")
            section_count = cur.fetchone()[0]
            check("seed: note sections", section_count > 0, f"{section_count} sections")

            cur.execute("SELECT count(*) FROM clinical_notes WHERE char_length = 0")
            empty_count = cur.fetchone()[0]
            check("integrity: no empty notes", empty_count == 0, f"{empty_count} empty notes")
    except Exception as exc:
        check("postgres: connection and schema/data", False, str(exc))


def check_services() -> None:
    try:
        result = subprocess.run(
            ["docker", "compose", "-p", "clincode", "ps", "--services", "--status", "running"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        running = set(result.stdout.split()) if result.returncode == 0 else set()
        missing = sorted(EXPECTED_SERVICES - running)
        check(
            "compose: five infrastructure services running",
            result.returncode == 0 and not missing,
            "all running"
            if not missing and result.returncode == 0
            else f"missing {missing}; {result.stderr.strip()}",
        )
    except OSError as exc:
        check("compose: five infrastructure services running", False, str(exc))

    qdrant_ok, qdrant_detail = http_status(f"{QDRANT_URL}/collections")
    check("qdrant: HTTP API reachable", qdrant_ok, qdrant_detail)

    try:
        secure = os.getenv("MINIO_SECURE", "false").strip().lower() in {"1", "true", "yes"}
        client = Minio(
            MINIO_ENDPOINT,
            access_key=os.getenv("MINIO_ROOT_USER", "clincode"),
            secret_key=os.getenv("MINIO_ROOT_PASSWORD", "clincode_dev_2026"),
            secure=secure,
        )
        exists = client.bucket_exists(MINIO_BUCKET)
        check("minio: private document bucket exists", exists, MINIO_BUCKET)
    except Exception as exc:
        check("minio: private document bucket exists", False, str(exc))

    try:
        with socket.create_connection(("localhost", 6379), timeout=3) as connection:
            connection.sendall(b"*1\r\n$4\r\nPING\r\n")
            response = connection.recv(32)
            redis_ok = response.startswith(b"+PONG")
            check("redis: PING", redis_ok, response.decode("ascii", errors="replace").strip())
    except OSError as exc:
        check("redis: PING", False, str(exc))

    mlflow_ok, mlflow_detail = http_status("http://localhost:5000/health")
    check("mlflow: health endpoint", mlflow_ok, mlflow_detail)


def check_git_safety() -> None:
    result = subprocess.run(
        ["git", "ls-files", "--", "data/raw/notes"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        check("compliance: raw notes excluded from Git", False, result.stderr.strip())
        return
    tracked = [
        path for path in result.stdout.splitlines() if path and Path(path).name != ".gitkeep"
    ]
    check(
        "compliance: no raw note files tracked",
        not tracked,
        "only placeholder files" if not tracked else repr(tracked[:5]),
    )


def check_tests() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    detail = (result.stdout + result.stderr).strip().splitlines()
    check(
        "domain: unit tests",
        result.returncode == 0,
        detail[-1] if detail else f"exit code {result.returncode}",
    )


def main() -> int:
    check_services()
    check_database()
    check_git_safety()
    check_tests()
    print()
    if FAILURES:
        print(f"M1 NOT COMPLETE - {len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("M1 COMPLETE - review the working tree and data permissions before tagging v0.1.0-M1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())