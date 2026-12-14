# ADR 0003 - Milestone 2 clinical NLP decisions

Status: accepted (M2)

- **D1** Train on n2c2/i2b2 2010 (data use agreement) or hand-corrected silver labels; evaluate ONLY on a separate hand-annotated gold set. MTSamples has no labels, and evaluating on rule-made labels is circular.
- **D2** Keep the spec's label sets: map i2b2 problem->condition, test->procedure, hypothetical->possible, associated_with_someone_else->family. Treatment is split by hand; historical and anatomy are annotated by hand.
- **D3** `entities.start_char`/`end_char` index `documents.deid_text`.
- **D4** 512-token windows with stride 128; each word keeps the prediction from the window where it sits farthest from an edge.
- **D5** SciSpacy is a fallback only when the ONNX model fails; provenance records it.
- **D6** `entities.normalized_text` added; `text` and offsets never change; ambiguous abbreviations expand only when the section names the meaning.
- **D7** Own concept table (`CC######`); no UMLS content without a UMLS licence.

Assertion is predicted for EVERY entity so `entities.assertion` is never NULL; FR-8's `codeable()` filter keeps `present` (+ `historical` when configured).