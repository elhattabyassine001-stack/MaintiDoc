"""Milestone 6 tests: evaluation metrics, dataset schema, and ME5 reference/ingestion checks."""

from __future__ import annotations

import json
from pathlib import Path

from maintidoc.text import references
from scripts.evaluate import compute_ndcg_at_k, compute_rr

ROOT = Path(__file__).resolve().parent.parent


def test_ndcg_and_rr_metrics():
    assert compute_rr([5, 2, 3], {2, 3}, k=10) == 0.5
    assert compute_rr([9, 8, 7], {2}, k=10) == 0.0
    # Ideal hit at rank 1 for single gold page -> nDCG = 1.0
    assert compute_ndcg_at_k([12, 12, 12], {12}, k=5) == 1.0
    # Two gold pages, hit at rank 1 and rank 3
    ndcg = compute_ndcg_at_k([2, 9, 3, 4, 5], {2, 3}, k=5)
    assert 0.85 < ndcg < 0.95


def test_me5_reference_extraction_covers_events_models_and_figures():
    refs = references(
        "Voir la Figure 13 et le Tableau 28 pour l'événement 551 sur ME5084 (5U84) et ME5012 (2U12)."
    )
    assert {"FIG-13", "TAB-28", "EVT-551", "ME5084", "ME5012"} <= refs
    # Ordinary durations must NOT be misclassified as events
    assert not any(r.startswith("EVT-") for r in references("Attendez 30 secondes ou 2 minutes."))


def test_me5_dataset_schema_integrity():
    path = ROOT / "eval" / "dataset_me5.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 48
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    valid_statuses = {"answered", "needs_clarification", "insufficient_evidence"}
    for case in cases:
        assert case["question"].strip()
        assert case["expected_status"] in valid_statuses
        assert isinstance(case["gold_pages"], list)
