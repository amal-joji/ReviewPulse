"""Automated tests for Recurring & Emerging Issue Detection Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_data import generate_synthetic_reviews
from issue_detector import IssueDetectionConfig, detect_issues
from nlp_engine import NLPEngine


def test_zero_baseline_requires_min_volume() -> None:
    """A jump from 0 to 2 complaints must NOT be flagged emerging when min_emerging_volume=5."""
    engine = NLPEngine()
    raw = pd.DataFrame(
        [
            {
                "review_id": "R1",
                "product_id": "P1",
                "product_name": "TestWash",
                "product_category": "Washing Machines",
                "review_date": "2026-12-05",
                "customer_rating": 1,
                "review_text": "Water leakage from the front door seal.",
                "verified_purchase": True,
            },
            {
                "review_id": "R2",
                "product_id": "P1",
                "product_name": "TestWash",
                "product_category": "Washing Machines",
                "review_date": "2026-12-06",
                "customer_rating": 1,
                "review_text": "Leaking water on the floor every cycle.",
                "verified_purchase": True,
            },
        ]
    )
    proc = engine.process_reviews(raw).df
    res = detect_issues(proc, config=IssueDetectionConfig(min_emerging_volume=5, min_recurring_volume=5))
    assert res.total_emerging_issues == 0
    assert bool(res.issues_df.loc[0, "is_zero_baseline"]) is True


def test_injected_spikes_detected_in_synthetic_data() -> None:
    """Verify WM-500 ProWash Leakage emerging spike is detected."""
    raw = generate_synthetic_reviews(num_reviews=5500, seed=42)
    proc = NLPEngine().process_reviews(raw).df
    res = detect_issues(proc)
    assert res.total_recurring_issues >= 5
    assert res.total_emerging_issues >= 3

    wm_leak = res.issues_df[
        (res.issues_df["product_name"] == "WM-500 ProWash")
        & (res.issues_df["issue_category"] == "Leakage")
    ]
    assert not wm_leak.empty
    assert bool(wm_leak.iloc[0]["is_emerging"]) is True
    assert int(wm_leak.iloc[0]["current_week_count"]) >= 25


def test_empty_and_invalid_dates() -> None:
    empty_res = detect_issues(pd.DataFrame())
    assert empty_res.issues_df.empty
    assert empty_res.total_emerging_issues == 0
