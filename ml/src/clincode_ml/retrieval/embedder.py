"""The query embedder, exported to ONNX so the pipeline image stays PyTorch-free.

M2 made a decision the guide should not quietly reverse: the pipeline image holds
onnxruntime and a tokenizer, nothing else. But hybrid retrieval needs a DENSE
query vector at serving time, and sentence-transformers pulls in torch. So the
same treatment the NER and assertion models got in M2 applies here - train/index
with PyTorch on the big machine, serve with onnxruntime on CPU, and prove parity.

bge-small-en-v1.5 pools the CLS token and L2-normalises. Both are done here, in
one place, so the index side and the query side cannot drift.
"""
from __future__ import annotations

import inspect
import json
import pathlib
import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384
MAX_LEN = 256
# bge asks for this prefix on the QUERY side only - the documents are embedded raw.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def export_onnx(out_dir: str = "artifacts/embedder/onnx", samples=()) -> float:
    """Export bge-small and prove the ONNX output matches PyTorch to 1e-4, the same
    tolerance M2 used. Returns the worst absolute difference.
    """
    import onnxruntime as ort
    import torch
    from transformers import AutoModel, AutoTokenizer

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    base_model = AutoModel.from_pretrained(MODEL, attn_implementation="eager").eval()

    class Cls(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            h = self.m(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).last_hidden_state
            return h[:, 0]  # CLS pooling, as bge specifies

    cls_model = Cls(base_model).eval()
    names = ["input_ids", "attention_mask", "token_type_ids"]
    dummy = tok(
        ["warm up", "second longer sample for dynamic tracing"],
        padding=True,
        return_tensors="pt",
    )
    sig = inspect.signature(torch.onnx.export).parameters
    test_samples = (
        list(samples)
        if samples
        else [
            "acute on chronic systolic heart failure",
            "chest pain",
            "type 2 diabetes mellitus with diabetic chronic kidney disease",
        ]
    )

    def _run_export(use_dynamo: bool) -> float:
        onnx_path = str(out / "model.onnx")
        if use_dynamo:
            batch_dim = torch.export.Dim("batch", min=1)
            seg_dim = torch.export.Dim("seg", min=1, max=512)
            dyn_shapes = {
                "input_ids": {0: batch_dim, 1: seg_dim},
                "attention_mask": {0: batch_dim, 1: seg_dim},
                "token_type_ids": {0: batch_dim, 1: seg_dim},
            }
            torch.onnx.export(
                cls_model,
                tuple(dummy[n] for n in names),
                onnx_path,
                input_names=names,
                output_names=["sentence_embedding"],
                dynamic_shapes=dyn_shapes,
                dynamo=True,
            )
        else:
            kw = {
                "input_names": names,
                "output_names": ["sentence_embedding"],
                "opset_version": 17,
                "do_constant_folding": False,
                "dynamic_axes": {n: {0: "batch", 1: "seg"} for n in names}
                | {"sentence_embedding": {0: "batch"}},
            }
            if "dynamo" in sig:
                kw["dynamo"] = False
            torch.onnx.export(
                cls_model,
                tuple(dummy[n] for n in names),
                onnx_path,
                **kw,
            )

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        out_name = sess.get_outputs()[0].name
        w = 0.0
        for text in test_samples:
            enc = tok([text], truncation=True, max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                ref = l2(cls_model(*[enc[n] for n in names]).numpy())
            got = l2(
                sess.run(
                    [out_name],
                    {n: enc[n].numpy().astype(np.int64) for n in names},
                )[0]
            )
            w = max(w, float(np.abs(ref - got).max()))
        return w

    worst = _run_export(use_dynamo=("dynamo" in sig))
    if worst > 1e-4 and "dynamo" in sig:
        worst = _run_export(use_dynamo=False)

    tok.save_pretrained(out)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "model": MODEL,
                "pooling": "cls",
                "normalised": True,
                "onnx_parity_max_abs": worst,
                "onnx_opset": 18 if "dynamo" in sig else 17,
                "dim": DIM,
            }
        ),
        encoding="utf-8",
    )
    print(f"embedder ONNX parity: max diff {worst:.2e} (tol 1e-4)")
    return worst


class OnnxEmbedder:
    """CPU query encoder used by the retrieve stage."""

    def __init__(
        self, model_dir: str = "artifacts/embedder/onnx", max_len: int = MAX_LEN
    ):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        d = pathlib.Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(d, use_fast=True)
        self.session = ort.InferenceSession(
            str(d / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_names = [x.name for x in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name
        self.max_len = max_len
        prov = d / "provenance.json"
        self.provenance = (
            json.loads(prov.read_text(encoding="utf-8")) if prov.exists() else {}
        )

    def encode(self, texts, is_query: bool = True) -> np.ndarray:
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        if is_query:
            batch = [QUERY_PREFIX + t for t in batch]
        enc = self.tok(
            batch,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="np",
        )
        feed = {n: enc[n].astype(np.int64) for n in self.input_names if n in enc}
        vec = l2(self.session.run([self.output_name], feed)[0])
        return vec[0] if single else vec