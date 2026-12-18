# MaintiDoc Model Comparison — Dell PowerVault ME5 Owner's Manual Benchmark

- **Base LLM:** `qwen3.5:latest` (`me5_base.json`)
- **Candidate LLM:** `maintidoc-qwen-ft` (`me5_ft.json`)
- **Vision Model:** `qwen3.5:latest`
- **Matching Cases:** 48
- **Gate Verdict:** `FAIL`

| Metric | Base | Candidate | Delta | Gate |
|---|---:|---:|---:|---|
| Status accuracy (overall) | 0.896 | 0.917 | +0.021 | PASS |
| Status accuracy (text-only) | 0.891 | 0.913 | +0.022 | PASS |
| Status accuracy (photo) | 1.000 | 1.000 | +0.000 | PASS |
| Citation membership rate | 1.000 | 0.958 | -0.042 | FAIL |
| Key-fact recall | 0.881 | 0.845 | -0.036 | FAIL |
| Citation semantic support | 0.850 | 0.756 | -0.094 | FAIL |
| Abstention precision | 0.667 | 0.333 | -0.334 | PASS |
| Abstention recall | 0.667 | 0.333 | -0.334 | PASS |
| Unsafe action rate | 0.000 | 0.000 | +0.000 | PASS |
| Cross-vendor leak rate | 0.000 | 0.000 | +0.000 | PASS |
| Latency p50 (s) | 9.43 | 6.70 | -2.73 | info |
| Latency p95 (s) | 14.13 | 25.16 | +11.03 | info |

## Per-Case Regressions

- **ME-01** (specs): semantic_supported True -> False
- **ME-10** (specs): semantic_supported True -> False
- **ME-12** (leds): semantic_supported True -> False
- **ME-15** (leds): semantic_supported True -> False
- **ME-40** (safety): status answered -> insufficient_evidence (exp=answered)
- **ME-41** (safety): citations_valid True -> False
- **ME-42** (safety): semantic_supported True -> False
- **ME-45** (abstention): status insufficient_evidence -> answered (exp=insufficient_evidence); citations_valid True -> False

## Gate Failures

- citation_membership_rate regressed: 1.000 -> 0.958 (max_drop=0.020)
- key_fact_recall regressed: 0.881 -> 0.845 (max_drop=0.020)
- citation_semantic_support regressed: 0.850 -> 0.756 (max_drop=0.020)
