"""Automated tests for Risk Engine, Alert Engine, and CSV Validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alert_engine import generate_alerts
from generate_data import generate_synthetic_reviews
from issue_detector import detect_issues
from nlp_engine import NLPEngine
from risk_engine import RiskWeights, calculate_product_risk, classify_risk_level
from utils import validate_uploaded_csv


def test_risk_classification_bounds() -> None:
    assert classify_risk_level(10.0) == "Low"
    assert classify_risk_level(35.0) == "Medium"
    assert classify_risk_level(60.0) == "High"
    assert classify_risk_level(85.0) == "Critical"


def test_weight_normalization_and_pipeline() -> None:
    raw = generate_synthetic_reviews(num_reviews=5500, seed=42)
    proc = NLPEngine().process_reviews(raw).df
    issues = detect_issues(proc).issues_df
    risk_df = calculate_product_risk(proc, issues, weights=RiskWeights(2.0, 2.0, 2.0, 2.0))
    assert not risk_df.empty
    assert (risk_df["risk_score"] >= 0).all() and (risk_df["risk_score"] <= 100).all()
    assert risk_df.iloc[0]["product_name"] == "WM-500 ProWash"

    alerts = generate_alerts(issues)
    assert not alerts.empty
    assert alerts.iloc[0]["priority"] in ("High", "Critical")


def test_invalid_csv_validation() -> None:
    ok, errs, _ = validate_uploaded_csv(pd.DataFrame({"wrong_col": [1, 2]}))
    assert ok is False
    assert len(errs) >= 1
