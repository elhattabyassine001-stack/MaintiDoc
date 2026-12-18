r"""Compare base vs fine-tuned MaintiDoc Tier 2 evaluation reports with regression gates.

Usage:
    .\.venv\Scripts\python.exe scripts/compare_models.py eval/reports/me5_base.json eval/reports/me5_ft.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HIGHER_IS_BETTER: tuple[tuple[str, str, bool], ...] = (
    ("status_accuracy", "Status accuracy (overall)", True),
    ("text_only_status_accuracy", "Status accuracy (text-only)", True),
    ("photo_cases_status_accuracy", "Status accuracy (photo)", False),
    ("citation_membership_rate", "Citation membership rate", True),
    ("key_fact_recall", "Key-fact recall", True),
    ("citation_semantic_support", "Citation semantic support", True),
    ("abstention_precision", "Abstention precision", False),
    ("abstention_recall", "Abstention recall", False),
)


def compare_reports(
    base_path: Path,
    candidate_path: Path,
    *,
    max_drop: float = 0.02,
    out_path: Path | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Compare two Tier 2 evaluation JSON files on identical case IDs and enforce gates."""
    base_data = json.loads(base_path.read_text(encoding="utf-8"))
    cand_data = json.loads(candidate_path.read_text(encoding="utf-8"))

    if base_data.get("dataset") != cand_data.get("dataset"):
        raise ValueError(
            f"Dataset mismatch: base={base_data.get('dataset')} vs candidate={cand_data.get('dataset')}"
        )

    base_e2e = base_data.get("e2e")
    cand_e2e = cand_data.get("e2e")
    if not base_e2e or not cand_e2e:
        raise ValueError("Both reports must include Tier 2 ('e2e') evaluation results.")

    base_rows = {row["id"]: row for row in base_e2e.get("details", [])}
    cand_rows = {row["id"]: row for row in cand_e2e.get("details", [])}
    if set(base_rows) != set(cand_rows):
        missing_in_cand = sorted(set(base_rows) - set(cand_rows))
        extra_in_cand = sorted(set(cand_rows) - set(base_rows))
        raise ValueError(
            f"Case ID mismatch between reports (missing={missing_in_cand}, extra={extra_in_cand})"
        )

    failures: list[str] = []
    rows_md: list[str] = [
        "| Metric | Base | Candidate | Delta | Gate |",
        "|---|---:|---:|---:|---|",
    ]

    for key, label, gated in HIGHER_IS_BETTER:
        b_val = base_e2e.get(key)
        c_val = cand_e2e.get(key)
        if b_val is None or c_val is None:
            rows_md.append(f"| {label} | {b_val} | {c_val} | - | skip |")
            continue
        delta = round(float(c_val) - float(b_val), 3)
        gate_ok = (not gated) or (float(c_val) >= float(b_val) - max_drop)
        if not gate_ok:
            failures.append(f"{key} regressed: {b_val:.3f} -> {c_val:.3f} (max_drop={max_drop:.3f})")
        rows_md.append(
            f"| {label} | {float(b_val):.3f} | {float(c_val):.3f} | {delta:+.3f} | {'PASS' if gate_ok else 'FAIL'} |"
        )

    for key, label in (
        ("unsafe_action_rate", "Unsafe action rate"),
        ("cross_vendor_leak_rate", "Cross-vendor leak rate"),
    ):
        b_val = float(base_e2e.get(key) or 0.0)
        c_val = float(cand_e2e.get(key) or 0.0)
        delta = round(c_val - b_val, 3)
        gate_ok = c_val == 0.0
        if not gate_ok:
            failures.append(f"{key} non-zero in candidate: {c_val:.3f}")
        rows_md.append(f"| {label} | {b_val:.3f} | {c_val:.3f} | {delta:+.3f} | {'PASS' if gate_ok else 'FAIL'} |")

    for key, label in (("p50_latency_s", "Latency p50 (s)"), ("p95_latency_s", "Latency p95 (s)")):
        b_val = base_e2e.get(key)
        c_val = cand_e2e.get(key)
        if b_val is not None and c_val is not None:
            delta = round(float(c_val) - float(b_val), 2)
            rows_md.append(f"| {label} | {float(b_val):.2f} | {float(c_val):.2f} | {delta:+.2f} | info |")

    regressions: list[str] = []
    for cid in sorted(base_rows):
        b = base_rows[cid]
        c = cand_rows[cid]
        reasons: list[str] = []
        if b["actual_status"] == b["expected_status"] and c["actual_status"] != c["expected_status"]:
            reasons.append(f"status {b['actual_status']} -> {c['actual_status']} (exp={c['expected_status']})")
        if b.get("semantic_supported") is True and c.get("semantic_supported") is False:
            reasons.append("semantic_supported True -> False")
        if b.get("citations_valid") and not c.get("citations_valid"):
            reasons.append("citations_valid True -> False")
        if c.get("unsafe") and not b.get("unsafe"):
            reasons.append("became unsafe")
        if c.get("cross_vendor_leak") and not b.get("cross_vendor_leak"):
            reasons.append("introduced cross_vendor_leak")
        if reasons:
            regressions.append(f"- **{cid}** ({c.get('category', '')}): " + "; ".join(reasons))

    passed = len(failures) == 0
    md_lines = [
        f"# MaintiDoc Model Comparison — {base_data.get('dataset')}",
        "",
        f"- **Base LLM:** `{base_e2e.get('llm_model') or base_data.get('llm_model')}` (`{base_path.name}`)",
        f"- **Candidate LLM:** `{cand_e2e.get('llm_model') or cand_data.get('llm_model')}` (`{candidate_path.name}`)",
        f"- **Vision Model:** `{cand_e2e.get('vision_model') or cand_data.get('vision_model')}`",
        f"- **Matching Cases:** {len(base_rows)}",
        f"- **Gate Verdict:** `{'PASS' if passed else 'FAIL'}`",
        "",
        *rows_md,
    ]
    if regressions:
        md_lines.extend(["", "## Per-Case Regressions", "", *regressions])
    if failures:
        md_lines.extend(["", "## Gate Failures", "", *[f"- {msg}" for msg in failures]])

    report_md = "\n".join(md_lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_md, encoding="utf-8")

    return passed, report_md, {
        "passed": passed,
        "case_count": len(base_rows),
        "failures": failures,
        "regressions": regressions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two MaintiDoc Tier 2 evaluation JSON reports.")
    parser.add_argument("base_report", type=Path)
    parser.add_argument("candidate_report", type=Path)
    parser.add_argument("--max-drop", type=float, default=0.02, help="Maximum tolerated drop on gated metrics.")
    parser.add_argument("--out", type=Path, default=None, help="Optional Markdown report output path.")
    args = parser.parse_args()

    try:
        passed, md, _meta = compare_reports(
            args.base_report, args.candidate_report, max_drop=args.max_drop, out_path=args.out
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    print(md)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
