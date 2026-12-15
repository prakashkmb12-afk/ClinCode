# ADR-0006: ICD-10-CM Hybrid Retrieval, ONNX Cross-Encoder Reranking, and Deterministic Coding Rules

- **Status:** Accepted
- **Milestone:** M3 (`v0.3.0-M3`)

## Context

Clinical entity mentions extracted in Milestone 2 vary between exact medical terminology and clinical shorthand (e.g., `CHF` vs. `Heart failure, unspecified`), while ICD-10-CM contains ~97.6k codes with strict specificity, billability, and mutual-exclusion (`Excludes1`) conventions.

## Decisions

1. **D1 — Hybrid Dense + BM25 Retrieval with RRF Fusion:** Index all ICD-10-CM descriptions and XML inclusion terms into Qdrant using named vectors: `dense` (`BAAI/bge-small-en-v1.5`, 384-d cosine) and `bm25` (deterministic 32-bit FNV-1a hashed Okapi BM25), fused via Reciprocal Rank Fusion ($k=60$).
2. **D2 — Sibling & Live-Error Hard-Negative Mining:** Train `cross-encoder/ms-marco-MiniLM-L-6-v2` strictly on the `val` split of `gold_codes.jsonl` using billable sibling codes, same-category cousins, and live hybrid retriever errors so the reranker learns fine-grained specificity boundaries.
3. **D3 — PyTorch-Free CPU Serving via ONNX Runtime:** Export both the query embedder (`OnnxEmbedder`) and cross-encoder (`OnnxReranker`) to ONNX with verified `<= 1e-4` max absolute difference against PyTorch recorded in `provenance.json`.
4. **D4 — Deterministic Coding Conventions Last:** Execute `modifiers -> specificity -> billability -> Excludes1` (`rules.apply_all`) after cross-encoder scoring so model scores never override billability or mutual-exclusion constraints.
5. **D5 — Deferred Calibration Columns:** Persist `calibrated_conf` and `band` as `NULL` in `code_suggestions` until Milestone 4 fits its calibration model on `raw_score`.