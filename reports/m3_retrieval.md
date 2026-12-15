# Milestone 3 Retrieval & Reranking Evaluation

- **Status:** `PASS`
- **Held-out Test Pairs:** 112 (Val pairs used for reranker training: 128)
- **Recall@5:** `0.9196` (Gate `>= 0.85`)
- **Recall@20:** `0.9196` (Gate `>= 0.90`)
- **Recall@1 / MRR:** `0.8750` / `0.8973`
- **Embedder ONNX Parity:** `1.30e-07`
- **Reranker ONNX Parity:** `2.15e-06`

## Per-Chapter Breakdown (Test Split)

| Chapter | N | Recall@1 | Recall@5 | Recall@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| E | 16 | 1.000 | 1.000 | 1.000 | 1.000 |
| G | 11 | 1.000 | 1.000 | 1.000 | 1.000 |
| I | 33 | 0.636 | 0.788 | 0.788 | 0.712 |
| J | 13 | 0.923 | 0.923 | 0.923 | 0.923 |
| K | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| M | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| N | 17 | 1.000 | 1.000 | 1.000 | 1.000 |
| R | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
