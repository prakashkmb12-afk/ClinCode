"""NER stage (FR-5): ONNX Bio_ClinicalBERT token classifier on CPU, sliding windows,
overlap merge, BIO decode to character spans in deid_text. If the ONNX model cannot be
loaded or run, the SciSpacy fallback answers instead (Decision D5) and provenance says so.
"""
from loguru import logger

from clincode_ml.ner.dataset import decode, encode_doc

from .. import config
from .onnx_model import OnnxModel, softmax

SCISPACY_MAP = {"DISEASE": "condition", "CHEMICAL": "medication"}


class NerStage:
    def __init__(self, model_dir: str = config.NER_MODEL_DIR):
        self.model, self._error = None, None
        try:
            self.model = OnnxModel(model_dir)
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            logger.error("NER ONNX model unavailable ({}); SciSpacy fallback will be used", exc)
        self._nlp = None

    @property
    def provenance(self) -> dict:
        if self.model is not None:
            return {"engine": "onnx", **self.model.provenance}
        return {
            "engine": "scispacy",
            "fallback": True,
            "model": config.SCISPACY_MODEL,
            "reason": str(self._error)[:200],
        }

    def predict(self, text: str) -> list[dict]:
        if self.model is not None:
            try:
                return self._predict_onnx(text)
            except Exception as exc:  # noqa: BLE001
                logger.error("ONNX NER failed ({}); falling back to SciSpacy", exc)
                self.model, self._error = None, exc
        return self._predict_scispacy(text)

    def _predict_onnx(self, text: str) -> list[dict]:
        enc = encode_doc(self.model.tokenizer, text)
        best: dict[int, tuple[int, str, float]] = {}  # word -> (edge distance, tag, p)
        for start in range(0, len(enc.windows), config.BATCH):
            batch = enc.windows[start : start + config.BATCH]
            probs = softmax(
                self.model.logits(
                    [w["input_ids"] for w in batch],
                    [w["attention_mask"] for w in batch],
                )
            )
            for w, p in zip(batch, probs):
                n, prev = len(w["input_ids"]), None
                for i, wid in enumerate(w["word_ids"]):
                    if wid is None or wid == prev:
                        prev = wid
                        continue
                    prev = wid
                    edge = min(i, n - 1 - i)  # distance from the window edge
                    k = int(p[i].argmax())
                    if wid not in best or edge > best[wid][0]:
                        best[wid] = (edge, self.model.labels[k], float(p[i][k]))
        tags = {wid: v[1] for wid, v in best.items()}
        conf = {wid: v[2] for wid, v in best.items()}
        ents = decode(tags, enc.word_spans, conf)
        for e in ents:
            e["text"], e["source"] = text[e["start"] : e["end"]], "onnx"
        return ents

    def _predict_scispacy(self, text: str) -> list[dict]:
        if self._nlp is None:
            try:
                import spacy

                self._nlp = spacy.load(config.SCISPACY_MODEL)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "NER model unavailable and SciSpacy fallback not installed "
                    "(see requirements-scispacy.txt)"
                ) from exc
        out = []
        for ent in self._nlp(text).ents:
            if ent.label_ in SCISPACY_MAP:
                out.append(
                    {
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "label": SCISPACY_MAP[ent.label_],
                        "conf": 0.5,
                        "text": ent.text,
                        "source": "scispacy",
                    }
                )
        return out
