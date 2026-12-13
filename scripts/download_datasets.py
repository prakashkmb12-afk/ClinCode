"""Stage explicitly authorized public code-set archives under data/raw/.

Credentialed corpora are intentionally not downloaded by this script.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MAX_ARCHIVE_BYTES = 2_000_000_000

ARCHIVES = (
    ("CLINCODE_ICD10CM_URL", "terminology/icd10cm_fy2026.zip"),
    ("CLINCODE_HCPCS_URL", "terminology/hcpcs_2026.zip"),
)


def download_https(url: str, target: Path) -> None:
    if urlparse(url).scheme.lower() != "https":
        raise ValueError("Only HTTPS source URLs are accepted")
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "ClinCode-M1-data-stager/2.0"})
    total = 0
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as out:
            if response.status != 200:
                raise RuntimeError(f"download returned HTTP {response.status}")
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError("archive exceeds the 2 GB staging limit")
                out.write(chunk)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def safe_extract(archive: Path, destination: Path) -> None:
    base = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        for member in zf.infolist():
            resolved = (destination / member.filename).resolve()
            if resolved != base and base not in resolved.parents:
                raise ValueError(f"unsafe ZIP member path: {member.filename}")
        zf.extractall(destination)


def main() -> int:
    for folder in (RAW / "terminology", RAW / "notes"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".gitkeep").touch(exist_ok=True)

    for env_name, relative in ARCHIVES:
        url = os.getenv(env_name, "").strip()
        if not url:
            print(f"[manual] Set {env_name} to the HTTPS URL for the exact approved release.")
            continue
        target = RAW / relative
        if target.exists():
            print(f"[skip] {target.relative_to(ROOT)} already exists; verify its checksum.")
            continue
        try:
            print(f"[get] {relative}")
            download_https(url, target)
            safe_extract(target, target.with_suffix(""))
            print(f"[done] extracted to {target.with_suffix('').relative_to(ROOT)}")
        except Exception as exc:
            print(f"[error] {env_name}: {exc}", file=sys.stderr)
            return 1

    print("Credentialed corpora (MIMIC/n2c2) require separate access approval and manual staging.")
    print("CPT is licensed content; do not download or redistribute without authorization.")
    print("Raw files are ignored by Git. DVC does not make them private or de-identified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())