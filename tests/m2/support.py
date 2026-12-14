"""Test fixtures that need no PyTorch: a real WordPiece fast tokenizer trained locally,
and tiny ONNX models with the SAME input/output contract as the exported BERT models
(input_ids, attention_mask -> logits), whose logits are a lookup per token id.
"""
import json
import pathlib

import numpy as np

CORPUS = [
    "Acute-on-chronic systolic heart failure. Denies chest pain. Family history of diabetes.",
    "Patient with possible sepsis. History of pneumonia. Started metformin 500 mg daily.",
    "No evidence of pneumonia. Mother with hypertension. Chest x-ray of the left lung.",
    "Shortness of breath when climbing stairs. Cannot rule out pulmonary embolism.",
    "Assessment and plan: continue lisinopril; echocardiogram ordered for the heart.",
] * 20


def make_tokenizer(out_dir: pathlib.Path):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import BertTokenizerFast

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[E]", "[/E]"]
    tok.train_from_iterator(
        CORPUS, trainers.WordPieceTrainer(vocab_size=400, special_tokens=specials)
    )
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", tok.token_to_id("[CLS]")),
            ("[SEP]", tok.token_to_id("[SEP]")),
        ],
    )
    fast = BertTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        additional_special_tokens=["[E]", "[/E]"],
    )
    fast.save_pretrained(out_dir)
    return fast


def _onnx(table: np.ndarray, path: pathlib.Path, pooled: bool):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes = [helper.make_node("Gather", ["table", "input_ids"], ["tok_logits"], axis=0)]
    out_shape = ["batch", table.shape[1]] if pooled else ["batch", "seq", table.shape[1]]
    if pooled:
        nodes.append(helper.make_node("ReduceMax", ["tok_logits"], ["logits"], axes=[1], keepdims=0))
    else:
        nodes.append(helper.make_node("Identity", ["tok_logits"], ["logits"]))
    graph = helper.make_graph(
        nodes,
        "tiny",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, out_shape)],
        initializer=[numpy_helper.from_array(table.astype(np.float32), "table")],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))


def make_ner_model(out_dir: pathlib.Path, tokenizer, rules: dict[str, str]):
    """rules: {word_piece: BIO_tag}; every other token predicts O."""
    from clincode_ml.labels import BIO_TAGS, TAG2ID

    table = np.zeros((len(tokenizer), len(BIO_TAGS)))
    table[:, TAG2ID["O"]] = 1.0
    for piece, tag in rules.items():
        tid = tokenizer.convert_tokens_to_ids(piece)
        table[tid] = 0.0
        table[tid, TAG2ID[tag]] = 3.0
    _onnx(table, out_dir / "model.onnx", pooled=False)
    (out_dir / "labels.json").write_text(json.dumps(BIO_TAGS))
    (out_dir / "provenance.json").write_text(json.dumps({"model": "tiny-ner", "run_id": "test"}))


def make_assertion_model(out_dir: pathlib.Path, tokenizer, cues: dict[str, str]):
    """cues: {word_piece: assertion}; logits max over tokens, default 'present'."""
    from clincode_ml.labels import ASSERT2ID, ASSERTIONS

    table = np.zeros((len(tokenizer), len(ASSERTIONS)))
    table[:, ASSERT2ID["present"]] = 1.0
    for piece, label in cues.items():
        table[tokenizer.convert_tokens_to_ids(piece), ASSERT2ID[label]] = 5.0
    _onnx(table, out_dir / "model.onnx", pooled=True)
    (out_dir / "labels.json").write_text(json.dumps(ASSERTIONS))
    (out_dir / "provenance.json").write_text(json.dumps({"model": "tiny-assert", "run_id": "test"}))
