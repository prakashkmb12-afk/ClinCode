"""Hybrid retrieval (FR-10): dense + BM25, fused with RRF, optionally reranked.

One class, used by the pipeline stage, by the evaluation harness and in M5
by the guideline analyst's tool. There is deliberately no second implementation
anywhere: a retriever that behaves differently in evaluation than in the pipeline
is how a project reports recall@5 of 0.9 and ships 0.6.
"""
from __future__ import annotations

import json
import pathlib
from qdrant_client import QdrantClient, models

from . import sparse
from .embedder import OnnxEmbedder
from .fusion import rrf
from .query import build_query

COLLECTION = "icd10"


class HybridRetriever:
    def __init__(
        self,
        url: str = "http://localhost:6333",
        bm25_state: str = "artifacts/retrieval/bm25.json",
        collection: str = COLLECTION,
        encoder=None,
        embedder_dir: str = "artifacts/embedder/onnx",
    ):
        self.client = QdrantClient(url=url, timeout=60)
        self.collection = collection
        self.bm25 = sparse.Bm25.load(
            json.loads(pathlib.Path(bm25_state).read_text(encoding="utf-8"))
        )
        self._encoder, self._embedder_dir = encoder, embedder_dir

    @property
    def encoder(self):
        """ONNX by default - the pipeline image has no PyTorch (ADR 0006 D10).
        Pass an encoder explicitly to use sentence-transformers on a dev box.
        """
        if self._encoder is None:
            self._encoder = OnnxEmbedder(self._embedder_dir)
        return self._encoder

    def _search(self, using: str, vector, limit: int, chapter: str | None = None):
        flt = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="chapter", match=models.MatchValue(value=chapter)
                    )
                ]
            )
            if chapter
            else None
        )
        return self.client.query_points(
            self.collection,
            query=vector,
            using=using,
            limit=limit,
            query_filter=flt,
            with_payload=True,
        ).points

    def retrieve(
        self,
        mention: str,
        section: str | None = None,
        normalized_text: str | None = None,
        top_k: int = 20,
        chapter: str | None = None,
    ) -> list[dict]:
        """Returns up to top_k candidates, RRF-fused, each with its payload and the
        rank it held in each retriever - which is what makes a disappointing result
        debuggable instead of mysterious.
        """
        query = build_query(mention, section, normalized_text)
        dense_hits = self._search(
            "dense", self.encoder.encode(query).tolist(), top_k, chapter
        )
        sv = sparse.to_qdrant(self.bm25.query_vector(query))
        sparse_hits = self._search(
            "bm25", models.SparseVector(**sv), top_k, chapter
        )
        payloads = {h.payload["code"]: h.payload for h in dense_hits + sparse_hits}
        ranks = {
            "dense": [h.payload["code"] for h in dense_hits],
            "bm25": [h.payload["code"] for h in sparse_hits],
        }
        fused = rrf(ranks)
        out = []
        for code, score in fused[:top_k]:
            p = payloads[code]
            out.append(
                {
                    "code": code,
                    "description": p["description"],
                    "text": p["text"],
                    "chapter": p["chapter"],
                    "billable": p["billable"],
                    "score": float(score),
                    "retriever_score": float(score),
                    "dense_rank": ranks["dense"].index(code) + 1
                    if code in ranks["dense"]
                    else None,
                    "bm25_rank": ranks["bm25"].index(code) + 1
                    if code in ranks["bm25"]
                    else None,
                    "query": query,
                }
            )
        return out