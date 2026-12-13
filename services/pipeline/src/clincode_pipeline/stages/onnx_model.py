"""Shared loader for an exported model directory:
model.onnx, tokenizer files, labels.json (index -> label), provenance.json.
"""
import hashlib
import json
import pathlib

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


class OnnxModel:
    def __init__(self, model_dir):
        d = pathlib.Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(d, use_fast=True)
        if not self.tokenizer.is_fast:
            raise RuntimeError("a fast tokenizer is required for character offsets")
        self.session = ort.InferenceSession(
            str(d / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.labels = json.loads((d / "labels.json").read_text())
        prov = d / "provenance.json"
        self.provenance = json.loads(prov.read_text()) if prov.exists() else {}
        self.provenance["onnx_sha256"] = hashlib.sha256(
            (d / "model.onnx").read_bytes()
        ).hexdigest()[:16]

    def logits(
        self, input_ids: list[list[int]], attention_mask: list[list[int]]
    ) -> np.ndarray:
        width = max(len(x) for x in input_ids)
        pad = self.tokenizer.pad_token_id
        ids = np.array(
            [x + [pad] * (width - len(x)) for x in input_ids], dtype=np.int64
        )
        mask = np.array(
            [m + [0] * (width - len(m)) for m in attention_mask], dtype=np.int64
        )
        return self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(x - x.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)
