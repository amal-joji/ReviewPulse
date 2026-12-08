"""Recurring and Emerging Issue Detection Engine for ReviewPulse AI.

Aggregates complaints by product and issue category across three time horizons:
- Current Week (most recent 7 days)
- Previous Week (days -14 to -7)
- Historical Baseline (weekly average prior to Previous Week)

Safely handles zero baselines and enforces minimum complaint volume thresholds
so tiny baselines cannot trigger false emerging-issue flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SEVERITY_ORDER = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}


@dataclass
class IssueDetectionConfig:
    """Configurable thresholds for recurring & emerging issue detection."""

    min_recurring_volume: int = 5
    min_emerging_volume: int = 5
    pct_increase_threshold: float = 50.0
    z_score_threshold: float = 2.0
    min_severity: str = "Low"
    min_priority: str = "Low"


@dataclass
class IssueDetectionResult:
    """Structured output of the recurring issue detection engine."""

    issues_df: pd.DataFrame
    multi_issue_products: pd.DataFrame
    daily_trend: pd.DataFrame
    weekly_trend: pd.DataFrame
    reference_date: Optional[pd.Timestamp]
    total_recurring_issues: int
    total_emerging_issues: int
    anomaly_method_note: str = ""


def _compute_severity(total_cnt: int, current_cnt: int, avg_rating: float, neg_share: float) -> str:
    """Determine issue severity from volume, rating impact, and negative sentiment share."""
    score = 0
    if total_cnt >= 40 or current_cnt >= 20:
        score += 3
    elif total_cnt >= 20 or current_cnt >= 10:
        score += 2
    elif total_cnt >= 8 or current_cnt >= 5:
        score += 1

    if avg_rating <= 1.6:
        score += 2
    elif avg_rating <= 2.3:
        score += 1

    if neg_share >= 0.85:
        score += 1

    if score >= 5:
        return "Critical"
    if score >= 3:
        return "High"
    if score >= 2:
        return "Medium"
    return "Low"


def _compute_priority(severity: str, is_emerging: bool, current_cnt: int) -> str:
    """Determine action priority combining severity and recent surge."""
    sev_rank = SEVERITY_ORDER.get(severity, 1)
    if sev_rank == 4 or (sev_rank == 3 and is_emerging and current_cnt >= 12):
        return "Critical"
    if sev_rank >= 3 or (is_emerging and sev_rank >= 2):
        return "High"
    if sev_rank == 2 or is_emerging:
        return "Medium"
    return "Low"


def detect_issues(
    df: pd.DataFrame,
    config: Optional[IssueDetectionConfig] = None,
    reference_date: Optional[pd.Timestamp] = None,
) -> IssueDetectionResult:
    """Detect recurring issues, emerging surges, and multi-issue products."""
    cfg = config or IssueDetectionConfig()
    empty_cols = [
        "product_id", "product_name", "product_category", "issue_category",
        "total_complaints", "current_week_count", "previous_week_count",
        "two_weeks_ago_count", "historical_count", "baseline_weekly_avg",
        "rolling_4wk_mean", "rolling_4wk_std", "rolling_z_score",
        "wow_pct_change", "wow_display", "vs_baseline_pct", "is_zero_baseline",
        "avg_rating", "avg_sentiment", "negative_share",
        "is_recurring", "is_emerging", "is_iforest_anomaly",
        "issue_status", "severity", "priority",
        "evidence_start_date", "evidence_end_date",
    ]
    empty_multi_cols = [
        "product_id", "product_name", "product_category",
        "active_issue_count", "emerging_issue_count", "issues_list", "total_complaints",
    ]
    empty_trend = pd.DataFrame(columns=["period", "product_name", "issue_category", "complaints"])

    if df is None or df.empty:
        return IssueDetectionResult(
            issues_df=pd.DataFrame(columns=empty_cols),
            multi_issue_products=pd.DataFrame(columns=empty_multi_cols),
            daily_trend=empty_trend,
            weekly_trend=empty_trend,
            reference_date=None,
            total_recurring_issues=0,
            total_emerging_issues=0,
            anomaly_method_note="No data available.",
        )

    work = df.copy()
    work["review_date"] = pd.to_datetime(work["review_date"], errors="coerce")
    work = work.dropna(subset=["review_date"])

    if work.empty:
        return IssueDetectionResult(
            issues_df=pd.DataFrame(columns=empty_cols),
            multi_issue_products=pd.DataFrame(columns=empty_multi_cols),
            daily_trend=empty_trend,
            weekly_trend=empty_trend,
            reference_date=None,
            total_recurring_issues=0,
            total_emerging_issues=0,
            anomaly_method_note="No valid review dates available.",
        )

    ref_ts = pd.Timestamp(reference_date) if reference_date is not None else work["review_date"].max()
    min_ts = work["review_date"].min()

    cur_start = ref_ts - timedelta(days=6)
    prev_start = ref_ts - timedelta(days=13)
    prev_end = ref_ts - timedelta(days=7)
    wk2_start = ref_ts - timedelta(days=20)
    wk2_end = ref_ts - timedelta(days=14)

    baseline_days = max(7, (prev_start - min_ts).days)
    baseline_weeks = max(1.0, baseline_days / 7.0)

    complaints = work[work["is_complaint"] & (work["primary_issue"] != "No Issue / Positive")].copy()
    if complaints.empty:
        return IssueDetectionResult(
            issues_df=pd.DataFrame(columns=empty_cols),
            multi_issue_products=pd.DataFrame(columns=empty_multi_cols),
            daily_trend=empty_trend,
            weekly_trend=empty_trend,
            reference_date=ref_ts,
            total_recurring_issues=0,
            total_emerging_issues=0,
            anomaly_method_note="No complaint reviews detected.",
        )

    # Daily and weekly complaint aggregations
    daily_trend = (
        complaints.assign(period=complaints["review_date"].dt.floor("D"))
        .groupby(["period", "product_name", "primary_issue"], as_index=False)
        .size()
        .rename(columns={"primary_issue": "issue_category", "size": "complaints"})
    )
    weekly_trend = (
        complaints.assign(period=complaints["review_date"].dt.to_period("W").apply(lambda p: p.start_time))
        .groupby(["period", "product_name", "primary_issue"], as_index=False)
        .size()
        .rename(columns={"primary_issue": "issue_category", "size": "complaints"})
    )

    rows: list[dict] = []
    group_cols = ["product_id", "product_name", "product_category", "primary_issue"]
    for (pid, pname, cat, issue), grp in complaints.groupby(group_cols, dropna=False):
        total_cnt = int(len(grp))
        cur_cnt = int(((grp["review_date"] >= cur_start) & (grp["review_date"] <= ref_ts)).sum())
        prev_cnt = int(((grp["review_date"] >= prev_start) & (grp["review_date"] <= prev_end)).sum())
        wk2_cnt = int(((grp["review_date"] >= wk2_start) & (grp["review_date"] <= wk2_end)).sum())
        hist_cnt = int((grp["review_date"] < prev_start).sum())
        baseline_avg = round(hist_cnt / baseline_weeks, 2)

        # Rolling 4-week baseline prior to current week (weeks -4..-1)
        prior_week_counts: list[int] = []
        for w_idx in range(1, 5):
            w_end = ref_ts - timedelta(days=7 * w_idx)
            w_start = ref_ts - timedelta(days=7 * w_idx + 6)
            if w_end >= min_ts:
                prior_week_counts.append(
                    int(((grp["review_date"] >= w_start) & (grp["review_date"] <= w_end)).sum())
                )
        if len(prior_week_counts) >= 2:
            r_mean = round(float(np.mean(prior_week_counts)), 2)
            r_std = round(float(np.std(prior_week_counts, ddof=0)), 2)
            denom = max(r_std, 1.0)
            z_score = round((cur_cnt - r_mean) / denom, 2)
        else:
            r_mean = baseline_avg
            r_std = 0.0
            z_score = 0.0

        # Safe WoW percentage change
        is_zero_base = False
        if prev_cnt == 0:
            if cur_cnt == 0:
                wow_pct: Optional[float] = 0.0
                wow_display = "0.0%"
            else:
                wow_pct = None
                wow_display = f"New (+{cur_cnt} vs 0)"
                is_zero_base = True
        else:
            wow_pct = round(((cur_cnt - prev_cnt) / prev_cnt) * 100.0, 1)
            wow_display = f"{wow_pct:+.1f}%"

        if baseline_avg <= 0.0:
            vs_base_pct: Optional[float] = None
        else:
            vs_base_pct = round(((cur_cnt - baseline_avg) / baseline_avg) * 100.0, 1)

        avg_rating = round(float(grp["customer_rating"].mean()), 2)
        avg_sent = round(float(grp["sentiment_compound"].mean()), 3)
        neg_share = round(float((grp["sentiment_label"] == "Negative").mean()), 3)

        is_recurring = total_cnt >= cfg.min_recurring_volume

        wow_triggered = (wow_pct is not None and wow_pct >= cfg.pct_increase_threshold) or is_zero_base
        base_triggered = vs_base_pct is not None and vs_base_pct >= cfg.pct_increase_threshold
        z_triggered = z_score >= cfg.z_score_threshold
        is_emerging = (cur_cnt >= cfg.min_emerging_volume) and (wow_triggered or base_triggered or z_triggered)

        # Differentiate issue status
        persist_floor = max(3, cfg.min_recurring_volume // 2)
        if is_emerging and (z_score >= cfg.z_score_threshold or (wow_pct is not None and wow_pct >= 150.0)):
            issue_status = "Sudden Complaint Spike"
        elif is_emerging and (is_zero_base or baseline_avg < 2.5):
            issue_status = "Newly Emerging Issue"
        elif cur_cnt >= persist_floor and prev_cnt >= persist_floor and wk2_cnt >= persist_floor:
            issue_status = "Persistently Unresolved Issue"
        elif is_emerging:
            issue_status = "Sudden Complaint Spike"
        elif is_recurring:
            issue_status = "Frequently Recurring Issue"
        else:
            issue_status = "Low-Volume / Monitor"

        severity = _compute_severity(total_cnt, cur_cnt, avg_rating, neg_share)
        priority = _compute_priority(severity, is_emerging, cur_cnt)

        rows.append(
            {
                "product_id": pid,
                "product_name": pname,
                "product_category": cat,
                "issue_category": issue,
                "total_complaints": total_cnt,
                "current_week_count": cur_cnt,
                "previous_week_count": prev_cnt,
                "two_weeks_ago_count": wk2_cnt,
                "historical_count": hist_cnt,
                "baseline_weekly_avg": baseline_avg,
                "rolling_4wk_mean": r_mean,
                "rolling_4wk_std": r_std,
                "rolling_z_score": z_score,
                "wow_pct_change": wow_pct,
                "wow_display": wow_display,
                "vs_baseline_pct": vs_base_pct,
                "is_zero_baseline": is_zero_base,
                "avg_rating": avg_rating,
                "avg_sentiment": avg_sent,
                "negative_share": neg_share,
                "is_recurring": is_recurring,
                "is_emerging": is_emerging,
                "is_iforest_anomaly": False,
                "issue_status": issue_status,
                "severity": severity,
                "priority": priority,
                "evidence_start_date": grp["review_date"].min().date().isoformat(),
                "evidence_end_date": grp["review_date"].max().date().isoformat(),
            }
        )

    issues_df = pd.DataFrame(rows)

    # Secondary anomaly detection via Isolation Forest when sufficient history exists
    anomaly_note = "Rolling 4-week Z-score active."
    if len(issues_df) >= 10 and (ref_ts - min_ts).days >= 21:
        feat = issues_df[["current_week_count", "rolling_4wk_mean", "rolling_z_score", "negative_share"]].fillna(0.0)
        iso = IsolationForest(contamination=0.15, random_state=42)
        preds = iso.fit_predict(feat)
        # Only flag positive anomalies (current week above rolling mean & min volume met)
        issues_df["is_iforest_anomaly"] = (
            (preds == -1)
            & (issues_df["current_week_count"] >= cfg.min_emerging_volume)
            & (issues_df["current_week_count"] > issues_df["rolling_4wk_mean"])
        )
        anomaly_note = "Rolling 4-week Z-score + Isolation Forest active."
    else:
        anomaly_note = "Rolling Z-score active (Isolation Forest skipped: < 10 issue groups or < 21 days history)."

    min_sev_rank = SEVERITY_ORDER.get(cfg.min_severity, 1)
    min_pri_rank = SEVERITY_ORDER.get(cfg.min_priority, 1)
    issues_df = issues_df[issues_df["severity"].map(SEVERITY_ORDER).fillna(1) >= min_sev_rank]
    issues_df = issues_df[issues_df["priority"].map(SEVERITY_ORDER).fillna(1) >= min_pri_rank]

    issues_df = issues_df.sort_values(
        by=["is_emerging", "rolling_z_score", "current_week_count", "total_complaints"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    active_issues = issues_df[issues_df["is_recurring"] | issues_df["is_emerging"]]
    multi_rows: list[dict] = []
    if not active_issues.empty:
        for (pid, pname, cat), pgrp in active_issues.groupby(["product_id", "product_name", "product_category"]):
            if len(pgrp) >= 2:
                multi_rows.append(
                    {
                        "product_id": pid,
                        "product_name": pname,
                        "product_category": cat,
                        "active_issue_count": int(len(pgrp)),
                        "emerging_issue_count": int(pgrp["is_emerging"].sum()),
                        "issues_list": ", ".join(pgrp["issue_category"].tolist()),
                        "total_complaints": int(pgrp["total_complaints"].sum()),
                    }
                )
    multi_df = (
        pd.DataFrame(multi_rows).sort_values("active_issue_count", ascending=False).reset_index(drop=True)
        if multi_rows
        else pd.DataFrame(columns=empty_multi_cols)
    )

    return IssueDetectionResult(
        issues_df=issues_df,
        multi_issue_products=multi_df,
        daily_trend=daily_trend,
        weekly_trend=weekly_trend,
        reference_date=ref_ts,
        total_recurring_issues=int(issues_df["is_recurring"].sum()),
        total_emerging_issues=int(issues_df["is_emerging"].sum()),
        anomaly_method_note=anomaly_note,
    )
