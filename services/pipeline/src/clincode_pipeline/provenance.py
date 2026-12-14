"""Per-run provenance: which model / dictionary version produced each stage's output.
Stored in pipeline_runs.model_versions (JSONB) next to the stage row.
"""
import platform
from datetime import datetime, timezone


def stamp(stage: str, versions: dict, started_at: datetime) -> dict:
    return {
        "stage": stage,
        "model_versions": {**versions, "python": platform.python_version()},
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc),
    }