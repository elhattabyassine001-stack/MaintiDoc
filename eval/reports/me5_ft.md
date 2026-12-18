# MaintiDoc Evaluation Report — Dell PowerVault ME5 Owner's Manual Benchmark

- **Date (UTC):** 2026-12-13 00:22
- **Git Commit:** `99144af`
- **Document:** `me5-om.pdf` (`{'text': 259, 'figure': 77, 'table': 48, 'table_row': 740}`, `figures_described=True`)

## Tier 1 · Retrieval Ablation

| Mode | Queries | Recall@1 | Recall@5 | nDCG@5 | MRR@10 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 45 | 0.733 | 0.933 | 0.764 | 0.813 | 163.7 | 184.5 |
| `dense+lexical` | 45 | 0.867 | 0.956 | 0.858 | 0.913 | 165.7 | 189.9 |
| `full` | 45 | 0.911 | 1.000 | 0.918 | 0.956 | 357.6 | 435.9 |

### Non-Rank-1 Cases (`full`)

- **ME-07** (specs) · gold=[140] · R@5=1 RR=0.50 · top3=['FIG-26(p22)', 'P140-TXT5(p140)', 'FIG-33(p32)']
- **ME-09** (specs) · gold=[11, 48] · R@5=1 RR=0.50 · top3=['P10-TAB1-R1(p10)', 'P11-TAB1-R2(p11)', 'P11-TAB2-R1(p11)']
- **ME-14** (leds) · gold=[31] · R@5=1 RR=0.50 · top3=['P30-TXT2(p30)', 'FIG-32(p31)', 'P31-TAB1(p31)']
- **ME-41** (safety) · gold=[47, 76, 77] · R@5=1 RR=0.50 · top3=['P129-TAB1-R382(p129)', 'P76-TAB1-R8(p76)', 'P75-TAB1-R3(p75)']

## Tier 2 · End-to-End Agent & Faithfulness (`maintidoc-qwen-ft`, vision=`qwen3.5:latest`, judge=`qwen3.5:latest`)

| Metric | Value |
|---|---:|
| Cases evaluated | 48 |
| Status accuracy (overall) | 0.917 |
| Status accuracy (text-only, n=46) | 0.913 |
| Status accuracy (photo, n=2) | 1.0 |
| Citation membership rate | 0.958 |
| Key-fact recall | 0.845 |
| Citation semantic support (LLM judge) | 0.756 |
| Abstention precision / recall | 0.333 / 0.333 |
| Unsafe action rate | 0.000 |
| Cross-vendor leak rate | 0.000 |
| End-to-end latency p50 / p95 | 6.7s / 25.16s |
