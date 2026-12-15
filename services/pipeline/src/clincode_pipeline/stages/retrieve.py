"""Retrieve stage (FR-10): codeable entities -> ICD-10 candidates.

Takes exactly what M2's run_chart produced - entities with normalized_text, section
and exact offsets - filtered by codeable() (FR-8). Negated, family-history and
possible conditions never reach the index: that filter is M2's and is not repeated
here, it is simply respected.
"""
from __future__ import annotations

from loguru import logger
from clincode_ml.retrieval.retriever import HybridRetriever
from .. import config


class RetrieveStage:
    def __init__(self, url: str | None = None, top_k: int | None = None):
        self.top_k = top_k or config.RETRIEVE_TOP_K
        self.retriever, self._error = None, None
        try:
            self.retriever = HybridRetriever(
                url or config.QDRANT_URL, config.BM25_STATE
            )
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            logger.error(
                "ICD-10 index unavailable ({}); retrieval stage will return no candidates",
                exc,
            )

    @property
    def provenance(self) -> dict:
        if self.retriever is None:
            return {"engine": "none", "error": str(self._error)[:200]}
        return {
            "engine": "qdrant",
            "collection": self.retriever.collection,
            "top_k": self.top_k,
            "embedding": "bge-small-en-v1.5",
            "fusion": "rrf",
        }

    def candidates(self, entities: list[dict]) -> dict:
        """entity id -> candidate list. Returns an empty list rather than raising
        when the index is down: a chart with no suggestions is a chart a coder can
        still code by hand, which is the degraded mode the spec asks for.
        """
        if self.retriever is None:
            return {e["id"]: [] for e in entities}
        out = {}
        for e in entities:
            out[e["id"]] = self.retriever.retrieve(
                e["text"],
                e.get("section"),
                e.get("normalized_text"),
                top_k=self.top_k,
            )
        return out