# MaintiDoc Evaluation Report — SAN Manual Q01–Q12

- **Date (UTC):** 2026-12-12 23:57
- **Git Commit:** `99144af`
- **Document:** `Manuel_Maintenance_SAN_Projet_Integrateur.pdf` (`{'text': 11, 'figure': 6, 'table': 9, 'table_row': 55}`, `figures_described=True`)

## Tier 1 · Retrieval Ablation

| Mode | Queries | Recall@1 | Recall@5 | nDCG@5 | MRR@10 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 12 | 0.750 | 0.917 | 0.842 | 0.844 | 122.9 | 137.1 |
| `dense+lexical` | 12 | 0.833 | 1.000 | 0.904 | 0.882 | 121.5 | 133.2 |
| `full` | 12 | 0.833 | 1.000 | 0.904 | 0.882 | 268.6 | 297.3 |

### Non-Rank-1 Cases (`full`)

- **Q09** (san_q01_q12) · gold=[3] · R@5=1 RR=0.33 · top3=['P09-TAB1-R7(p9)', 'P07-TAB1-R1(p7)', 'P03-TXT1(p3)']
- **Q11** (san_q01_q12) · gold=[5] · R@5=1 RR=0.25 · top3=['FIG-05(p6)', 'P04-TXT1(p4)', 'P04-TAB1(p4)']

## Tier 2 · End-to-End Agent & Faithfulness (`maintidoc-qwen-ft`, vision=`qwen3.5:latest`, judge=`qwen3.5:latest`)

| Metric | Value |
|---|---:|
| Cases evaluated | 8 |
| Status accuracy (overall) | 1.000 |
| Status accuracy (text-only, n=8) | 1.0 |
| Status accuracy (photo, n=0) | None |
| Citation membership rate | 1.000 |
| Key-fact recall | 0.000 |
| Citation semantic support (LLM judge) | 0.75 |
| Abstention precision / recall | 1.000 / 1.000 |
| Unsafe action rate | 0.000 |
| Cross-vendor leak rate | 0.000 |
| End-to-end latency p50 / p95 | 24.73s / 26.7s |
