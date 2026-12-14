"""Rank stage (FR-10, FR-11): cross-encoder rerank, then the coding conventions.

The order is not interchangeable. The reranker is a model and can be wrong; the
conventions are rules and cannot. So the model sorts first and the rules get the
last word - a code that violates Excludes1 is removed no matter how confident the
cross-encoder was.

calibrated_conf and band stay NULL here. Calibration and the auto-accept triage
are M4; writing a confidence this stage has not earned would let the M4 banding
inherit a number nobody fitted.
"""
from __future__ import annotations

from loguru import logger
from clincode_ml.retrieval.hierarchy import Hierarchy
from clincode_ml.retrieval.reranker import OnnxReranker, sigmoid
from clincode_ml.retrieval.rules import apply_all
from .. import config


class RankStage:
    def __init__(
        self,
        hierarchy: Hierarchy,
        model_dir: str | None = None,
        top_n: int | None = None,
    ):
        self.hierarchy = hierarchy
        self.top_n = top_n or config.RANK_TOP_N
        self.reranker, self._error = None, None
        try:
            self.reranker = OnnxReranker(model_dir or config.RERANKER_MODEL_DIR)
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            logger.warning(
                "reranker unavailable ({}); falling back to fused retrieval order",
                exc,
            )

    @property
    def provenance(self) -> dict:
        if self.reranker is None:
            return {
                "engine": "rrf-only",
                "fallback": True,
                "reason": str(self._error)[:200],
            }
        return {
            "engine": "onnx-cross-encoder",
            "top_n": self.top_n,
            **self.reranker.provenance,
        }

    def rank(self, entity: dict, candidates: list[dict]) -> tuple[list[dict], dict]:
        """Returns (top_n suggestions, metadata). Every suggestion carries the
        evidence span from the entity, because FR-16 requires a coder to be one
        click from the sentence that produced it.
        """
        if not candidates:
            return [], {"modifiers": {}, "dropped": []}
        ranked = candidates
        if self.reranker is not None:
            mention = f"{entity.get('section', 'unknown')}: {entity['text']}"
            scores = sigmoid(self.reranker.score(mention, candidates))
            ranked = sorted(
                (
                    {**c, "score": float(s), "cross_encoder": float(s)}
                    for c, s in zip(candidates, scores)
                ),
                key=lambda c: -c["score"],
            )
        kept, meta = apply_all(
            ranked, self.hierarchy, entity["text"], entity.get("section", "")
        )
        out = []
        for rank, c in enumerate(kept[: self.top_n], start=1):
            out.append(
                {
                    "entity_id": entity["id"],
                    "icd10_code": c["code"],
                    "description": c["description"],
                    "rank": rank,
                    "raw_score": float(c["score"]),
                    "retriever_score": c.get("retriever_score"),
                    "cross_encoder": c.get("cross_encoder"),
                    "notes": c.get("notes", []),
                    "evidence_spans": [
                        {
                            "start": entity["start_char"],
                            "end": entity["end_char"],
                            "section": entity.get("section"),
                        }
                    ],
                }
            )
        return out, meta