# ResearchIQ evaluation

Mode: **synthetic-demo**
Run: 2026-12-10T10:25:39.023311+00:00 | Commit: 71c9131
Model: unknown | Embeddings: unknown

Scored 16 of 16 questions; 0 pending.

| Measure | Value | Denominator |
|---|---:|---:|
| Recall@5 (comparison: all returned sources) | 1.000 | 13 |
| MRR | 1.000 | 13 |
| Router accuracy | 1.000 | 16 |
| Abstention pass | 1.000 | 2 |
| Injection pass | 1.000 | 1 |
| Groundedness (1–5) | n/a | 0 |
| Citation validity | 1.000 | 17 |
| Citation relevance | 1.000 | 17 |

Latency (ms): {'median': 0.0, 'max': 0}
Judge vs human (counts): {'pairs': 0, 'exact': 0, 'within_one': 0}

| Category | Scored | Mean recall |
|---|---:|---:|
| abstention | 2 | n/a |
| compare | 4 | 1.0 |
| factual | 5 | 1.0 |
| prompt_injection | 1 | n/a |
| visual | 4 | 1.0 |

## Failure audit

- q10 — Ingestion / UI team: Check figure extraction and displayed image
- q11 — Ingestion / UI team: Check figure extraction and displayed image
- q12 — Ingestion / UI team: Check figure extraction and displayed image
- q13 — Ingestion / UI team: Check figure extraction and displayed image

Paper/page matching allows ±1 page. Inspect figure labels and actual crops manually.
The same model family can overrate its answers. Review the gold labels and human ratings.
Demo and mock scores only exercise the evaluation software.
