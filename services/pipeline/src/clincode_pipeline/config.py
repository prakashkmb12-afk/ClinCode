"""Pipeline settings from the environment."""
import os
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[4]
load_dotenv(_ROOT / ".env")

_DB_USER = os.getenv("DB_USER", "clincode")
_DB_PASS = os.getenv("DB_PASS", "clincode_dev_2026")
_DB_HOST = os.getenv("DB_HOST", "localhost")
_DB_PORT = os.getenv("DB_PORT", "5432")
_DB_NAME = os.getenv("DB_NAME", "clincode")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql+psycopg://{_DB_USER}:{_DB_PASS}@{_DB_HOST}:{_DB_PORT}/{_DB_NAME}",
)
BATCH = int(os.getenv("ONNX_BATCH", "8"))
NER_MODEL_DIR = os.getenv("NER_MODEL_DIR", "artifacts/ner/onnx")
ASSERTION_MODEL_DIR = os.getenv("ASSERTION_MODEL_DIR", "artifacts/assertion/onnx")
SCISPACY_MODEL = os.getenv("SCISPACY_MODEL", "en_ner_bc5cdr_md")
INCLUDE_HISTORICAL = os.getenv("INCLUDE_HISTORICAL", "0") == "1"
RUN_STATUS_OK = os.getenv("PIPELINE_RUN_STATUS_OK", "succeeded")
