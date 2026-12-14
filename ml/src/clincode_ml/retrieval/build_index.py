"""DVC stage: embed the ICD-10 records into Qdrant with dense AND sparse vectors.

python -m clincode_ml.retrieval.build_index --codes data/processed/icd10_codes.jsonl

Named vectors, one collection: "dense" (bge-small-en-v1.5, cosine) and "bm25"
(sparse, computed by retrieval/sparse.py). The BM25 statistics are saved next to
the collection, because a query vector built from different document frequencies
than the index is a silent accuracy loss that no test would catch.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from qdrant_client import QdrantClient, models

from ..data.prepare_icd10 import index_text
from . import sparse
from .embedder import DIM, MODEL as EMBED_MODEL, export_onnx, l2

COLLECTION = "icd10"
STATE = pathlib.Path("artifacts/retrieval/bm25.json")


def read_records(path) -> list[dict]:
    return [
        json.loads(line)
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def ensure_collection(client: QdrantClient, name: str = COLLECTION) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            "dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )
    # payload indexes: the retriever filters by chapter when the M5 guideline
    # analyst scopes a search, and an unindexed payload filter is a full scan.
    for field in ("chapter", "category", "billable"):
        client.create_payload_index(
            name,
            field,
            models.PayloadSchemaType.BOOL
            if field == "billable"
            else models.PayloadSchemaType.KEYWORD,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="data/processed/icd10_codes.jsonl")
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    records = read_records(a.codes)
    texts = [index_text(r) for r in records]

    bm25 = sparse.Bm25().fit(texts)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(bm25.state()), encoding="utf-8")

    encoder = SentenceTransformer(EMBED_MODEL)
    # Export the same checkpoint to ONNX now, so the serving query vectors come
    # from the identical weights that produced the index (ADR 0006 D10).
    export_onnx(samples=texts[:20])

    client = QdrantClient(url=a.url, timeout=120)
    ensure_collection(client)

    for start in range(0, len(records), a.batch):
        chunk = records[start : start + a.batch]
        chunk_text = texts[start : start + a.batch]
        # documents are embedded WITHOUT the bge query prefix - see embedder.py
        dense = l2(
            encoder.encode(
                chunk_text, normalize_embeddings=True, show_progress_bar=False
            )
        )
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=start + i,
                    vector={
                        "dense": dense[i].tolist(),
                        "bm25": models.SparseVector(
                            **sparse.to_qdrant(bm25.document_vector(chunk_text[i]))
                        ),
                    },
                    payload={
                        "code": r["code"],
                        "description": r["description"],
                        "chapter": r["chapter"],
                        "block": r["block"],
                        "category": r["category"],
                        "billable": r["billable"],
                        "excludes1": r["excludes1"],
                        "text": chunk_text[i],
                    },
                )
                for i, r in enumerate(chunk)
            ],
        )
        print(f"indexed {min(start + a.batch, len(records))}/{len(records)}", end="\r")

    count = client.count(COLLECTION).count
    print(
        f"\n{count} codes indexed in '{COLLECTION}' (dense + bm25), "
        f"BM25 state -> {STATE}"
    )
    return 0 if count == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())