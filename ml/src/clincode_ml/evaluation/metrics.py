"""Pure metric functions shared by eval_ner / eval_assertion and their tests."""
from collections import Counter

from sklearn.metrics import confusion_matrix, f1_score


def span_prf(gold: list[tuple], pred: list[tuple]) -> dict:
    """Exact-match (doc, start, end, label) precision / recall / F1, overall and per label."""

    def prf(g, p):
        tp = len(g & p)
        pr = tp / len(p) if p else 0.0
        rc = tp / len(g) if g else 0.0
        return {
            "precision": pr,
            "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "support": len(g),
        }

    g, p = set(gold), set(pred)
    labels = sorted({x[-1] for x in g | p})
    return {
        "overall": prf(g, p),
        "per_label": {
            lab: prf({x for x in g if x[-1] == lab}, {x for x in p if x[-1] == lab})
            for lab in labels
        },
    }


def assertion_scores(y_true: list[str], y_pred: list[str]) -> dict:
    """Macro F1 over the classes present in the gold labels, plus per-class F1."""
    labels = sorted(set(y_true))
    per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(per.mean()) if len(per) else 0.0,
        "per_class": {lab: float(v) for lab, v in zip(labels, per)},
        "support": dict(Counter(y_true)),
        "labels": labels,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }