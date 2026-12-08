"""Explainable Product Risk Scoring Engine for ReviewPulse AI.

Computes a transparent 0-100 prioritization heuristic from four configurable factors:
1. Complaint Frequency (25% default): Complaint rate and volume relative to fleet.
2. Negative Sentiment Proportion (25% default): Share of product reviews rated Negative.
3. Issue Severity (25% default): Weighted severity of active recurring/emerging issues.
4. Recent Complaint Growth (25% default): Week-over-week complaint acceleration.

IMPORTANT: This score is an operational prioritization heuristic for triage,
NOT a clinically or statistically validated probability of physical product failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

RISK_METHODOLOGY_NOTE = (
    "Disclaimer: The Product Risk Score (0-100) is a deterministic operational "
    "prioritization heuristic designed to help engineering and quality teams triage "
    "customer feedback. It is NOT a statistically or clinically validated probability "
    "of physical product failure."
)

SEVERITY_POINTS = {"Low": 20.0, "Medium": 45.0, "High": 75.0, "Critical": 100.0}


@dataclass
class RiskWeights:
    """Configurable weights for product risk scoring (auto-normalized to sum to 1.0)."""

    complaint_frequency: float = 0.25
    negative_sentiment: float = 0.25
    issue_severity: float = 0.25
    recent_growth: float = 0.25

    def normalized(self) -> tuple[float, float, float, float]:
        total = (
            max(0.0, self.complaint_frequency)
            + max(0.0, self.negative_sentiment)
            + max(0.0, self.issue_severity)
            + max(0.0, self.recent_growth)
        )
        if total <= 0:
            return (0.25, 0.25, 0.25, 0.25)
        return (
            max(0.0, self.complaint_frequency) / total,
            max(0.0, self.negative_sentiment) / total,
            max(0.0, self.issue_severity) / total,
            max(0.0, self.recent_growth) / total,
        )


def classify_risk_level(score: float) -> str:
    """Classify a 0-100 risk score into Low, Medium, High, or Critical."""
    if score >= 75.0:
        return "Critical"
    if score >= 50.0:
        return "High"
    if score >= 25.0:
        return "Medium"
    return "Low"


def calculate_product_risk(
    df: pd.DataFrame,
    issues_df: pd.DataFrame,
    weights: Optional[RiskWeights] = None,
) -> pd.DataFrame:
    """Compute explainable 0-100 risk scores and factor breakdowns per product."""
    cols = [
        "product_id", "product_name", "product_category",
        "total_reviews", "complaint_count", "complaint_rate_pct",
        "negative_pct", "avg_rating", "current_week_complaints",
        "previous_week_complaints", "freq_score", "neg_score",
        "sev_score", "growth_score", "risk_score", "risk_level",
        "health_score", "top_risk_driver",
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    w_freq, w_neg, w_sev, w_growth = (weights or RiskWeights()).normalized()

    prod_groups = df.groupby(["product_id", "product_name", "product_category"], dropna=False)
    max_complaints = max(1, int(df[df["is_complaint"]].groupby("product_id").size().max()) if df["is_complaint"].any() else 1)

    rows: list[dict] = []
    for (pid, pname, cat), grp in prod_groups:
        total_rev = int(len(grp))
        comp_cnt = int(grp["is_complaint"].sum())
        comp_rate = (comp_cnt / total_rev) if total_rev > 0 else 0.0
        neg_rate = float((grp["sentiment_label"] == "Negative").mean()) if total_rev > 0 else 0.0
        avg_rating = round(float(grp["customer_rating"].mean()), 2) if total_rev > 0 else 0.0

        # 1. Frequency score (0-100): blend of relative volume and complaint rate
        rel_vol = (comp_cnt / max_complaints) * 100.0
        rate_scaled = min(100.0, comp_rate * 200.0)  # 50% complaint rate -> 100
        freq_score = round(min(100.0, 0.5 * rel_vol + 0.5 * rate_scaled), 1)

        # 2. Negative sentiment score (0-100): 50% negative reviews -> 100
        neg_score = round(min(100.0, neg_rate * 200.0), 1)

        # 3. Severity score (0-100) & 4. Recent growth score (0-100) from issues_df
        p_issues = issues_df[issues_df["product_id"] == pid] if (issues_df is not None and not issues_df.empty) else pd.DataFrame()
        if not p_issues.empty:
            sev_vals = p_issues["severity"].map(SEVERITY_POINTS).fillna(20.0)
            weights_vol = p_issues["total_complaints"].clip(lower=1)
            sev_score = round(float(np.average(sev_vals, weights=weights_vol)), 1)

            cur_wk = int(p_issues["current_week_count"].sum())
            prev_wk = int(p_issues["previous_week_count"].sum())
            if prev_wk == 0:
                growth_pct = 100.0 if cur_wk >= 5 else (cur_wk * 15.0)
            else:
                growth_pct = max(0.0, ((cur_wk - prev_wk) / prev_wk) * 100.0)
            # 200%+ WoW growth -> 100 score
            growth_score = round(min(100.0, growth_pct / 2.0), 1)
        else:
            sev_score = 0.0
            growth_score = 0.0
            cur_wk = 0
            prev_wk = 0

        risk_score = round(
            min(100.0, w_freq * freq_score + w_neg * neg_score + w_sev * sev_score + w_growth * growth_score),
            1,
        )
        risk_level = classify_risk_level(risk_score)
        health_score = round(max(0.0, 100.0 - risk_score), 1)

        contributions = {
            "Complaint Frequency": w_freq * freq_score,
            "Negative Sentiment": w_neg * neg_score,
            "Issue Severity": w_sev * sev_score,
            "Recent Growth": w_growth * growth_score,
        }
        top_driver = max(contributions, key=lambda k: contributions[k])

        rows.append(
            {
                "product_id": pid,
                "product_name": pname,
                "product_category": cat,
                "total_reviews": total_rev,
                "complaint_count": comp_cnt,
                "complaint_rate_pct": round(comp_rate * 100.0, 1),
                "negative_pct": round(neg_rate * 100.0, 1),
                "avg_rating": avg_rating,
                "current_week_complaints": cur_wk,
                "previous_week_complaints": prev_wk,
                "freq_score": freq_score,
                "neg_score": neg_score,
                "sev_score": sev_score,
                "growth_score": growth_score,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "health_score": health_score,
                "top_risk_driver": top_driver,
            }
        )

    return pd.DataFrame(rows).sort_values("risk_score", ascending=False).reset_index(drop=True)
