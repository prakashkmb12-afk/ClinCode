"""Cross-encoder reranker (FR-10): training, ONNX export and CPU inference.

Bi-encoder retrieval scores the mention and the code separately; the cross-encoder
reads them TOGETHER, which is why it can tell E11.21 from E11.22 and the retriever
cannot. It is slow, so it only ever sees the top 20.

Training runs on a GPU; serving runs on CPU through ONNX, exactly as M2 did for
the NER and assertion models - the pipeline image still has no PyTorch in it.
"""
from __future__ import annotations

import inspect
import json
import pathlib
import numpy as np

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 256


def train(
    rows,
    out_dir: str = "artifacts/reranker/model",
    epochs: int = 2,
    batch: int = 32,
    lr: float = 2e-5,
    seed: int = 42,
):
    """rows: [{'mention', 'text', 'label'}] from hard_negatives.build_pairs."""
    import mlflow
    import torch
    from sentence_transformers import InputExample
    from sentence_transformers.cross_encoder import CrossEncoder
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    model = CrossEncoder(BASE, num_labels=1, max_length=MAX_LEN)
    examples = [
        InputExample(texts=[r["mention"], r["text"]], label=float(r["label"]))
        for r in rows
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=batch)
    model.fit(
        train_dataloader=loader,
        epochs=epochs,
        warmup_steps=int(0.1 * len(loader)),
        optimizer_params={"lr": lr},
        show_progress_bar=True,
    )
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "base_model": BASE,
                "rows": len(rows),
                "positives": sum(r["label"] for r in rows),
                "max_length": MAX_LEN,
            }
        ),
        encoding="utf-8",
    )
    mlflow.log_params(
        {"reranker_base": BASE, "reranker_rows": len(rows), "reranker_epochs": epochs}
    )
    return model


def export_onnx(
    model_dir: str = "artifacts/reranker/model",
    out_dir: str = "artifacts/reranker/onnx",
    samples=(),
) -> float:
    """Export plus a parity proof, the same contract M2 used: max absolute logit
    difference against PyTorch must be <= 1e-4 on real inputs, and the number is
    written into provenance.json so verify_m3.py can check it without re-running.
    """
    import onnxruntime as ort
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    src, out = pathlib.Path(model_dir), pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        src, attn_implementation="eager"
    ).eval()
    tok = AutoTokenizer.from_pretrained(src, use_fast=True)

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).logits

    logits_model = Logits(base_model).eval()
    dummy = tok(
        [("warm up", "text"), ("second clinical mention", "second icd10 description")],
        padding=True,
        return_tensors="pt",
    )
    names = ["input_ids", "attention_mask", "token_type_ids"]
    sig = inspect.signature(torch.onnx.export).parameters
    test_samples = list(samples) if samples else [("chest pain", "Chest pain, unspecified")]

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
                logits_model,
                tuple(dummy[n] for n in names),
                onnx_path,
                input_names=names,
                output_names=["rerank_logits"],
                dynamic_shapes=dyn_shapes,
                dynamo=True,
            )
        else:
            kw = {
                "input_names": names,
                "output_names": ["rerank_logits"],
                "opset_version": 17,
                "do_constant_folding": False,
                "dynamic_axes": {n: {0: "batch", 1: "seg"} for n in names}
                | {"rerank_logits": {0: "batch"}},
            }
            if "dynamo" in sig:
                kw["dynamo"] = False
            torch.onnx.export(
                logits_model,
                tuple(dummy[n] for n in names),
                onnx_path,
                **kw,
            )

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        out_name = sess.get_outputs()[0].name
        w = 0.0
        for mention, text in test_samples:
            enc = tok(
                [(mention, text)],
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            )
            with torch.no_grad():
                ref = logits_model(*[enc[n] for n in names]).numpy()
            got = sess.run(
                [out_name], {n: enc[n].numpy().astype(np.int64) for n in names}
            )[0]
            w = max(w, float(np.abs(ref - got).max()))
        return w

    worst = _run_export(use_dynamo=("dynamo" in sig))
    if worst > 1e-4 and "dynamo" in sig:
        worst = _run_export(use_dynamo=False)

    tok.save_pretrained(out)
    for f in ("provenance.json",):
        if (src / f).exists():
            (out / f).write_text((src / f).read_text(encoding="utf-8"), encoding="utf-8")

    prov = (
        json.loads((out / "provenance.json").read_text(encoding="utf-8"))
        if (out / "provenance.json").exists()
        else {}
    )
    prov.update(
        {
            "onnx_parity_max_abs": worst,
            "onnx_opset": 18 if "dynamo" in sig else 17,
        }
    )
    (out / "provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    print(f"reranker ONNX parity: max diff {worst:.2e} (tol 1e-4)")
    return worst


class OnnxReranker:
    """CPU scorer used by the pipeline stage. Loaded once per worker."""

    def __init__(self, model_dir: str = "artifacts/reranker/onnx", batch: int = 16):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        d = pathlib.Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(d, use_fast=True)
        self.session = ort.InferenceSession(
            str(d / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_names = [x.name for x in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name
        self.batch = batch
        prov = d / "provenance.json"
        self.provenance = (
            json.loads(prov.read_text(encoding="utf-8")) if prov.exists() else {}
        )

    def score(self, mention: str, candidates: list[dict]) -> list[float]:
        pairs = [(mention, c["text"]) for c in candidates]
        out: list[float] = []
        for i in range(0, len(pairs), self.batch):
            enc = self.tok(
                pairs[i : i + self.batch],
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="np",
            )
            feed = {n: enc[n].astype(np.int64) for n in self.input_names if n in enc}
            out += self.session.run([self.output_name], feed)[0].reshape(-1).tolist()
        return out


def sigmoid(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))