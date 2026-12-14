"""Fine-tune Bio_ClinicalBERT as the assertion classifier (GPU recommended).

python -m clincode_ml.assertion.train_assertion --train data/annotation/train.jsonl \
    --gold data/annotation/gold.jsonl --out artifacts/assertion/model

Inputs come from context.build_input (shared with the pipeline). Augmented templates are
added to TRAINING only. Loss is class-weighted (present dominates real notes).
"""
import argparse
import json
import pathlib
from collections import Counter

import mlflow
import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from ..data.gold import read_jsonl, split_of
from ..labels import ASSERT2ID, ASSERTIONS
from .augment import examples
from .context import E_CLOSE, E_OPEN, build_input, sentence_spans

BASE = "emilyalsentzer/Bio_ClinicalBERT"


def rows_from_docs(docs):
    rows = []
    for d in docs:
        spans = sentence_spans(d["text"])
        for e in d["entities"]:
            rows.append(
                (
                    build_input(d["text"], e["start"], e["end"], e.get("section"), spans),
                    ASSERT2ID[e["assertion"]],
                )
            )
    return rows


class Rows(torch.utils.data.Dataset):
    def __init__(self, tok, rows, max_len=256):
        self.enc = tok([r[0] for r in rows], truncation=True, max_length=max_len)
        self.labels = [r[1] for r in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "labels": self.labels[i],
        }


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss


def compute_metrics(p):
    pred = np.argmax(p.predictions, axis=-1)
    present = sorted(set(p.label_ids.tolist()))
    per = f1_score(p.label_ids, pred, labels=present, average=None, zero_division=0)
    out = {"macro_f1": float(per.mean())}
    out.update({f"f1_{ASSERTIONS[c]}": float(v) for c, v in zip(present, per)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", default="artifacts/assertion/model")
    ap.add_argument("--augment-per-class", type=int, default=200)
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=True)
    tok.add_special_tokens({"additional_special_tokens": [E_OPEN, E_CLOSE]})
    train = rows_from_docs(read_jsonl(a.train))
    train += [
        (
            build_input(x["text"], x["start"], x["end"], x["section"]),
            ASSERT2ID[x["assertion"]],
        )
        for x in examples(a.augment_per_class, a.seed)
    ]
    val = rows_from_docs(
        [d for d in read_jsonl(a.gold) if split_of(d["document_id"]) == "val"]
    )

    counts = Counter(lab for _, lab in train)
    weights = torch.tensor(
        [len(train) / (len(ASSERTIONS) * max(counts[i], 1)) for i in range(len(ASSERTIONS))],
        dtype=torch.float,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE,
        num_labels=len(ASSERTIONS),
        id2label=dict(enumerate(ASSERTIONS)),
        label2id=ASSERT2ID,
    )
    model.resize_token_embeddings(len(tok))

    args = TrainingArguments(
        output_dir=f"{a.out}_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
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

    with mlflow.start_run(run_name="assertion-bio-clinicalbert") as run:
        mlflow.log_params(
            {
                "base_model": BASE,
                "train_rows": len(train),
                "class_counts": json.dumps({ASSERTIONS[k]: v for k, v in counts.items()}),
            }
        )
        trainer = WeightedTrainer(
            model=model,
            args=args,
            train_dataset=Rows(tok, train),
            eval_dataset=Rows(tok, val),
            tokenizer=tok,
            data_collator=DataCollatorWithPadding(tok),
            compute_metrics=compute_metrics,
            class_weights=weights,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        trainer.train()
        metrics = trainer.evaluate()
        trainer.save_model(a.out)
        tok.save_pretrained(a.out)
        out = pathlib.Path(a.out)
        (out / "labels.json").write_text(json.dumps(ASSERTIONS))
        (out / "provenance.json").write_text(
            json.dumps(
                {
                    "model": "assertion",
                    "base_model": BASE,
                    "run_id": run.info.run_id,
                    "val_macro_f1": metrics.get("eval_macro_f1"),
                }
            )
        )
        mlflow.log_artifacts(a.out, artifact_path="model")
        print(f"val macro-F1 {metrics.get('eval_macro_f1'):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
