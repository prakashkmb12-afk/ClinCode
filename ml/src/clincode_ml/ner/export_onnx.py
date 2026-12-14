"""Export a fine-tuned model directory to ONNX and prove parity with PyTorch.

python -m clincode_ml.ner.export_onnx --model artifacts/ner/model --out artifacts/ner/onnx \
    --task token --gold data/annotation/gold.jsonl
python -m clincode_ml.ner.export_onnx --model artifacts/assertion/model \
    --out artifacts/assertion/onnx --task sequence --gold data/annotation/gold.jsonl

Parity: on 20 gold VAL inputs, max logit difference <= 1e-4 and identical argmax.
Exit 1 otherwise. The output directory is exactly what the pipeline stages load.
"""
import argparse
import json
import pathlib
import shutil
import sys

import numpy as np
import onnxruntime as ort
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from ..assertion.context import build_input, sentence_spans
from ..data.gold import read_jsonl, split_of

TOL = 1e-4


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def samples(task, gold_path, n=20):
    docs = [d for d in read_jsonl(gold_path) if split_of(d["document_id"]) == "val"]
    if task == "token":
        return [d["text"] for d in docs][:n]
    out = []
    for d in docs:
        spans = sentence_spans(d["text"])
        out += [
            build_input(d["text"], e["start"], e["end"], e.get("section"), spans)
            for e in d["entities"]
        ]
    return out[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["token", "sequence"], required=True)
    ap.add_argument("--gold", required=True)
    a = ap.parse_args()

    cls = (
        AutoModelForTokenClassification
        if a.task == "token"
        else AutoModelForSequenceClassification
    )
    model = cls.from_pretrained(a.model).eval()
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dummy = tok(["warm up text"], return_tensors="pt")
    axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch", 1: "seq"} if a.task == "token" else {0: "batch"},
    }
    torch.onnx.export(
        Logits(model),
        (dummy["input_ids"], dummy["attention_mask"]),
        str(out / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes=axes,
        opset_version=17,
        do_constant_folding=True,
    )
    tok.save_pretrained(out)
    for f in ("labels.json", "provenance.json"):
        shutil.copy(pathlib.Path(a.model) / f, out / f)

    sess = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    worst, mismatches = 0.0, 0
    for text in samples(a.task, a.gold):
        enc = tok([text], truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            ref = Logits(model)(enc["input_ids"], enc["attention_mask"]).numpy()
        got = sess.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].numpy().astype(np.int64),
                "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
            },
        )[0]
        worst = max(worst, float(np.abs(ref - got).max()))
        mismatches += int((ref.argmax(-1) != got.argmax(-1)).sum())

    prov = json.loads((out / "provenance.json").read_text())
    prov.update({"onnx_parity_max_abs": worst, "onnx_opset": 17})
    (out / "provenance.json").write_text(json.dumps(prov))
    print(f"ONNX parity: max diff {worst:.2e} (tol {TOL}), argmax mismatches {mismatches}")
    return 0 if worst <= TOL and mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
