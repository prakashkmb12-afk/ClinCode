"""Fine-tune Bio_ClinicalBERT for token classification (GPU recommended).

python -m clincode_ml.ner.train_ner --train data/annotation/train.jsonl \
    --gold data/annotation/gold.jsonl --out artifacts/ner/model

Validation = gold VAL half; the TEST half is never seen here. Metric: seqeval
entity-level F1, strict IOB2. Runs inside an MLflow run (MLFLOW_TRACKING_URI).
"""
import argparse
import json
import pathlib

import mlflow
import numpy as np
import torch
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from ..data.gold import read_jsonl, split_of
from ..labels import BIO_TAGS, ID2TAG, TAG2ID
from .dataset import encode_doc

BASE = "emilyalsentzer/Bio_ClinicalBERT"


class Windows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {
            "input_ids": r["input_ids"],
            "attention_mask": r["attention_mask"],
            "labels": r["labels"],
        }


def windows(tokenizer, docs):
    rows, bad = [], 0
    for d in docs:
        enc = encode_doc(tokenizer, d["text"], d["entities"])
        rows += enc.windows
        bad += len(enc.misaligned)
    return rows, bad


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=-1)
    y_true, y_pred = [], []
    for pr, lab in zip(preds, p.label_ids):
        keep = lab != -100
        y_true.append([ID2TAG[int(x)] for x in lab[keep]])
        y_pred.append([ID2TAG[int(x)] for x in pr[keep]])
    return {"span_f1": f1_score(y_true, y_pred, mode="strict", scheme=IOB2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", default="artifacts/ner/model")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=True)
    train_rows, bad_tr = windows(tok, read_jsonl(a.train))
    val_docs = [d for d in read_jsonl(a.gold) if split_of(d["document_id"]) == "val"]
    val_rows, bad_val = windows(tok, val_docs)
    print(
        f"{len(train_rows)} train / {len(val_rows)} val windows; "
        f"misaligned entities: train={bad_tr}, val={bad_val}"
    )

    model = AutoModelForTokenClassification.from_pretrained(
        BASE, num_labels=len(BIO_TAGS), id2label=ID2TAG, label2id=TAG2ID
    )
    args = TrainingArguments(
        output_dir=f"{a.out}_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="span_f1",
        greater_is_better=True,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        save_total_limit=2,
        seed=a.seed,
        fp16=torch.cuda.is_available(),
        report_to=["mlflow"],
        logging_steps=50,
    )

    with mlflow.start_run(run_name="ner-bio-clinicalbert") as run:
        mlflow.log_params(
            {
                "base_model": BASE,
                "train_windows": len(train_rows),
                "misaligned_train": bad_tr,
            }
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=Windows(train_rows),
            eval_dataset=Windows(val_rows),
            tokenizer=tok,
            data_collator=DataCollatorForTokenClassification(tok),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        trainer.train()
        metrics = trainer.evaluate()
        trainer.save_model(a.out)
        tok.save_pretrained(a.out)
        out = pathlib.Path(a.out)
        (out / "labels.json").write_text(json.dumps(BIO_TAGS))
        (out / "provenance.json").write_text(
            json.dumps(
                {
                    "model": "ner",
                    "base_model": BASE,
                    "run_id": run.info.run_id,
                    "val_span_f1": metrics.get("eval_span_f1"),
                }
            )
        )
        mlflow.log_artifacts(a.out, artifact_path="model")
        print(f"best val span-F1 {metrics.get('eval_span_f1'):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
