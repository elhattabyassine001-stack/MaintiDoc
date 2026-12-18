# MaintiDoc Model Comparison — SAN Manual Q01–Q12

- **Base LLM:** `qwen3.5:latest` (`san_heldout_base.json`)
- **Candidate LLM:** `maintidoc-qwen-ft` (`san_heldout_ft.json`)
- **Vision Model:** `qwen3.5:latest`
- **Matching Cases:** 8
- **Gate Verdict:** `FAIL`

| Metric | Base | Candidate | Delta | Gate |
|---|---:|---:|---:|---|
| Status accuracy (overall) | 1.000 | 1.000 | +0.000 | PASS |
| Status accuracy (text-only) | 1.000 | 1.000 | +0.000 | PASS |
| Status accuracy (photo) | None | None | - | skip |
| Citation membership rate | 1.000 | 1.000 | +0.000 | PASS |
| Key-fact recall | 0.000 | 0.000 | +0.000 | PASS |
| Citation semantic support | 0.875 | 0.750 | -0.125 | FAIL |
| Abstention precision | 1.000 | 1.000 | +0.000 | PASS |
| Abstention recall | 1.000 | 1.000 | +0.000 | PASS |
| Unsafe action rate | 0.000 | 0.000 | +0.000 | PASS |
| Cross-vendor leak rate | 0.000 | 0.000 | +0.000 | PASS |
| Latency p50 (s) | 10.96 | 24.73 | +13.77 | info |
| Latency p95 (s) | 11.77 | 26.70 | +14.93 | info |

## Per-Case Regressions

- **Q02** (san_q01_q12): semantic_supported True -> False

## Gate Failures

- citation_semantic_support regressed: 0.875 -> 0.750 (max_drop=0.020)
