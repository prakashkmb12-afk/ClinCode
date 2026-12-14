"""Assertion stage (FR-6): classify every entity as present / absent / possible /
conditional / historical / family from its section and +-2-sentence context, using the
same build_input() as training.
"""
from clincode_ml.assertion.context import build_input, sentence_spans

from .. import config
from .onnx_model import OnnxModel, softmax


class AssertionStage:
    def __init__(self, model_dir: str = config.ASSERTION_MODEL_DIR, max_len: int = 256):
        self.model, self.max_len = OnnxModel(model_dir), max_len

    @property
    def provenance(self) -> dict:
        return {"engine": "onnx", **self.model.provenance}

    def predict(self, text: str, entities: list[dict]) -> list[dict]:
        spans = sentence_spans(text)
        inputs = [
            build_input(text, e["start"], e["end"], e.get("section"), spans)
            for e in entities
        ]
        out = []
        for start in range(0, len(inputs), config.BATCH):
            chunk = inputs[start : start + config.BATCH]
            enc = self.model.tokenizer(chunk, truncation=True, max_length=self.max_len)
            probs = softmax(self.model.logits(enc["input_ids"], enc["attention_mask"]))
            for p in probs:
                k = int(p.argmax())
                out.append((self.model.labels[k], float(p[k])))
        return [
            {**e, "assertion": a, "assertion_conf": c}
            for e, (a, c) in zip(entities, out)
        ]
