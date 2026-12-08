"""Shared utilities, theme styling, data validation, and pipeline orchestration for ReviewPulse AI."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from alert_engine import AlertConfig, generate_alerts
from generate_data import generate_synthetic_reviews
from issue_detector import IssueDetectionConfig, detect_issues
from nlp_engine import NLPEngine
from risk_engine import RISK_METHODOLOGY_NOTE, RiskWeights, calculate_product_risk

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "reviews.csv"

REQUIRED_COLUMNS = [
    "review_id",
    "product_id",
    "product_name",
    "product_category",
    "review_date",
    "customer_rating",
    "review_text",
    "verified_purchase",
]

MANDATORY_UPLOAD_FIELDS = ["review_text", "product_name", "review_date"]

COLUMN_ALIASES: dict[str, list[str]] = {
    "review_id": ["review_id", "id", "rev_id", "feedback_id"],
    "product_id": ["product_id", "sku", "item_id", "prod_id", "asin"],
    "product_name": ["product_name", "product", "model", "item", "item_name", "product_title", "appliance"],
    "product_category": ["product_category", "category", "dept", "department", "segment", "line"],
    "review_date": ["review_date", "date", "created_at", "timestamp", "submitted_at", "review_dt"],
    "customer_rating": ["customer_rating", "rating", "stars", "score", "star_rating"],
    "review_text": ["review_text", "review", "comment", "comments", "feedback", "text", "body", "description"],
    "verified_purchase": ["verified_purchase", "verified", "is_verified", "verified_buyer"],
}

RISK_COLORS = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Medium": "#F59E0B",
    "Low": "#10B981",
}

SENTIMENT_COLORS = {
    "Positive": "#10B981",
    "Neutral": "#64748B",
    "Negative": "#EF4444",
}


def apply_enterprise_theme() -> None:
    """Inject custom dark-navy enterprise SaaS CSS and render sidebar branding."""
    st.markdown(
        """
        <style>
        /* Global Dark Navy Theme */
        .stApp {
            background: radial-gradient(circle at top right, #111F3C 0%, #080E1E 55%, #060A16 100%);
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1325 0%, #070C1A 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.14);
        }
        [data-testid="stHeader"] {
            background: rgba(8, 14, 30, 0.75);
            backdrop-filter: blur(8px);
        }
        h1, h2, h3, h4 {
            color: #F8FAFC !important;
            letter-spacing: -0.02em;
        }
        /* KPI Cards */
        .rp-kpi-card {
            background: linear-gradient(145deg, rgba(19, 32, 60, 0.92), rgba(12, 21, 41, 0.95));
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
            margin-bottom: 10px;
        }
        .rp-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 6px;
            font-weight: 600;
        }
        .rp-kpi-value {
            font-size: 1.9rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .rp-kpi-sub {
            font-size: 0.8rem;
            color: #38BDF8;
            margin-top: 6px;
        }
        /* Alert & Info Cards */
        .rp-alert-card {
            background: linear-gradient(145deg, rgba(22, 34, 62, 0.95), rgba(13, 21, 40, 0.98));
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 14px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.25);
        }
        .rp-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .rp-banner-demo {
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.85rem;
            color: #BAE6FD;
            margin-bottom: 14px;
        }
        .rp-section-card {
            background: rgba(15, 25, 48, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render ReviewPulse AI branding and active dataset status in sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 8px 4px 14px 4px; border-bottom: 1px solid rgba(148,163,184,0.15); margin-bottom: 12px;">
                <div style="font-size: 1.3rem; font-weight: 800; color: #38BDF8; letter-spacing: -0.02em;">
                    ReviewPulse AI
                </div>
                <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">
                    Customer Feedback &amp; Early Warning System
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        source_label = st.session_state.get("data_source_label", "Synthetic Demo Dataset (5,500 reviews)")
        st.caption(f"Active Dataset: **{source_label}**")
        if st.session_state.get("is_synthetic_demo", True):
            st.info(
                "Demonstration Mode: Using reproducible synthetic appliance reviews "
                "(not actual customer feedback).",
                icon="ℹ️",
            )


def render_kpi_card(label: str, value: str | int, subtext: str = "", accent: str = "#38BDF8") -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="rp-kpi-card">
            <div class="rp-kpi-label">{label}</div>
            <div class="rp-kpi-value">{value}</div>
            <div class="rp-kpi-sub" style="color: {accent};">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(level: str) -> str:
    """Return an HTML pill badge for Low/Medium/High/Critical."""
    color = RISK_COLORS.get(level, "#64748B")
    return (
        f'<span class="rp-badge" style="background:{color}22; color:{color}; '
        f'border:1px solid {color}66;">{level}</span>'
    )


def style_plotly_fig(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    """Apply consistent dark-navy styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 25, 48, 0.45)",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=20, r=20, t=48 if title else 24, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1")),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.15)"),
    )
    return fig


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Auto-detect likely schema mappings from uploaded CSV column names."""
    norm_lookup = {re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_"): c for c in columns}
    mapping: dict[str, str | None] = {}
    used_cols: set[str] = set()

    for target, aliases in COLUMN_ALIASES.items():
        matched: str | None = None
        for alias in aliases:
            if alias in norm_lookup and norm_lookup[alias] not in used_cols:
                matched = norm_lookup[alias]
                used_cols.add(matched)
                break
        mapping[target] = matched
    return mapping


def apply_column_mapping_and_clean(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    remove_duplicates: bool = True,
) -> tuple[bool, list[str], pd.DataFrame, dict[str, int]]:
    """Map arbitrary CSV columns to ReviewPulse schema, normalize types, and clean data."""
    errors: list[str] = []
    stats = {"raw_rows": 0, "missing_text_dropped": 0, "invalid_dates_dropped": 0, "duplicates_removed": 0, "final_rows": 0}

    if df is None or df.empty:
        return False, ["Uploaded CSV file is empty."], pd.DataFrame(), stats

    stats["raw_rows"] = int(len(df))
    for req in MANDATORY_UPLOAD_FIELDS:
        src = mapping.get(req)
        if not src or src not in df.columns:
            errors.append(f"Mandatory field '{req}' is not mapped to any CSV column.")

    if errors:
        return False, errors, pd.DataFrame(), stats

    out = pd.DataFrame()
    out["review_text"] = df[mapping["review_text"]].fillna("").astype(str).str.strip()
    out["product_name"] = df[mapping["product_name"]].fillna("Unknown Product").astype(str).str.strip()
    out["review_date"] = pd.to_datetime(df[mapping["review_date"]], errors="coerce")

    # Optional fields with sensible defaults / derivation
    if mapping.get("product_category") and mapping["product_category"] in df.columns:
        out["product_category"] = df[mapping["product_category"]].fillna("Uncategorized").astype(str).str.strip()
    else:
        out["product_category"] = "Uploaded Products"

    if mapping.get("product_id") and mapping["product_id"] in df.columns:
        out["product_id"] = df[mapping["product_id"]].fillna("").astype(str).str.strip()
        empty_pid = out["product_id"] == ""
        out.loc[empty_pid, "product_id"] = out.loc[empty_pid, "product_name"].apply(
            lambda x: "PROD-" + re.sub(r"[^A-Z0-9]+", "", x.upper())[:8]
        )
    else:
        out["product_id"] = out["product_name"].apply(
            lambda x: "PROD-" + re.sub(r"[^A-Z0-9]+", "", x.upper())[:8]
        )

    if mapping.get("customer_rating") and mapping["customer_rating"] in df.columns:
        # Support strings like "4 stars" or numeric ratings
        raw_rat = df[mapping["customer_rating"]].astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False)
        out["customer_rating"] = pd.to_numeric(raw_rat, errors="coerce").fillna(3).round().clip(1, 5).astype(int)
    else:
        out["customer_rating"] = 3

    if mapping.get("verified_purchase") and mapping["verified_purchase"] in df.columns:
        raw_ver = df[mapping["verified_purchase"]].astype(str).str.strip().str.lower()
        out["verified_purchase"] = raw_ver.isin(["true", "1", "yes", "y", "verified"])
    else:
        out["verified_purchase"] = True

    # Drop missing review texts
    missing_mask = out["review_text"] == ""
    stats["missing_text_dropped"] = int(missing_mask.sum())
    out = out[~missing_mask].copy()

    # Drop invalid dates
    bad_date_mask = out["review_date"].isna()
    stats["invalid_dates_dropped"] = int(bad_date_mask.sum())
    out = out[~bad_date_mask].copy()

    if out.empty:
        return False, ["No valid rows remain after removing empty reviews and invalid dates."], pd.DataFrame(), stats

    # Deduplicate
    if remove_duplicates:
        norm_txt = out["review_text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        dup_mask = pd.DataFrame({"p": out["product_name"].str.lower(), "t": norm_txt}).duplicated(keep="first")
        stats["duplicates_removed"] = int(dup_mask.sum())
        out = out[~dup_mask].copy()

    if mapping.get("review_id") and mapping["review_id"] in df.columns:
        out["review_id"] = df.loc[out.index, mapping["review_id"]].fillna("").astype(str).str.strip()
        missing_id = out["review_id"] == ""
        out.loc[missing_id, "review_id"] = [f"REV-{i:05d}" for i in range(1, int(missing_id.sum()) + 1)]
    else:
        out["review_id"] = [f"REV-{i:05d}" for i in range(1, len(out) + 1)]

    out = out[REQUIRED_COLUMNS].sort_values("review_date").reset_index(drop=True)
    stats["final_rows"] = int(len(out))
    return True, errors, out, stats


def get_sample_csv_template() -> bytes:
    """Return a sample CSV template matching the ReviewPulse schema."""
    sample = pd.DataFrame(
        [
            {
                "review_id": "REV-00001",
                "product_id": "PROD-WM500",
                "product_name": "WM-500 ProWash",
                "product_category": "Washing Machines",
                "review_date": "2026-12-01",
                "customer_rating": 1,
                "review_text": "Water leaking from the front door seal during every spin cycle.",
                "verified_purchase": True,
            },
            {
                "review_id": "REV-00002",
                "product_id": "PROD-RF900",
                "product_name": "RF-900 FrostGuard",
                "product_category": "Refrigerators",
                "review_date": "2026-12-02",
                "customer_rating": 5,
                "review_text": "Quiet compressor and consistent cooling performance.",
                "verified_purchase": True,
            },
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


def validate_uploaded_csv(df: pd.DataFrame) -> tuple[bool, list[str], pd.DataFrame]:
    """Validate an uploaded DataFrame against required ReviewPulse schema."""
    errors: list[str] = []
    if df is None or df.empty:
        return False, ["Uploaded CSV file is empty."], pd.DataFrame()

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return False, errors, pd.DataFrame()

    cleaned = df.copy()
    cleaned["review_date"] = pd.to_datetime(cleaned["review_date"], errors="coerce")
    invalid_dates = int(cleaned["review_date"].isna().sum())
    if invalid_dates == len(cleaned):
        errors.append("All rows have invalid or unparseable 'review_date' values.")
        return False, errors, pd.DataFrame()

    if invalid_dates > 0:
        cleaned = cleaned.dropna(subset=["review_date"]).copy()

    cleaned["customer_rating"] = pd.to_numeric(cleaned["customer_rating"], errors="coerce").fillna(3).clip(1, 5).astype(int)
    cleaned["review_text"] = cleaned["review_text"].fillna("").astype(str)
    cleaned["verified_purchase"] = cleaned["verified_purchase"].fillna(False).astype(bool)

    return True, errors, cleaned


def run_full_pipeline(
    raw_df: pd.DataFrame,
    issue_cfg: IssueDetectionConfig | None = None,
    alert_cfg: AlertConfig | None = None,
    risk_weights: RiskWeights | None = None,
    n_clusters: int = 8,
) -> dict[str, Any]:
    """Execute NLP, issue detection, risk scoring, and alert generation on raw reviews."""
    nlp = NLPEngine(n_clusters=n_clusters)
    nlp_res = nlp.process_reviews(raw_df)
    i_cfg = issue_cfg or st.session_state.get("issue_cfg", IssueDetectionConfig())
    a_cfg = alert_cfg or st.session_state.get("alert_cfg", AlertConfig())
    r_wts = risk_weights or st.session_state.get("risk_weights", RiskWeights())

    issue_res = detect_issues(nlp_res.df, config=i_cfg)
    risk_df = calculate_product_risk(nlp_res.df, issue_res.issues_df, weights=r_wts)
    alerts_df = generate_alerts(issue_res.issues_df, config=a_cfg)

    return {
        "raw_df": raw_df,
        "processed_df": nlp_res.df,
        "cluster_summary": nlp_res.cluster_summary,
        "cluster_representatives": nlp_res.cluster_representatives or {},
        "clustering_warning": nlp_res.clustering_warning,
        "duplicate_count": nlp_res.duplicate_count,
        "missing_text_count": nlp_res.missing_text_count,
        "issues_df": issue_res.issues_df,
        "multi_issue_products": issue_res.multi_issue_products,
        "daily_trend": issue_res.daily_trend,
        "weekly_trend": issue_res.weekly_trend,
        "anomaly_method_note": issue_res.anomaly_method_note,
        "reference_date": issue_res.reference_date,
        "total_recurring_issues": issue_res.total_recurring_issues,
        "total_emerging_issues": issue_res.total_emerging_issues,
        "risk_df": risk_df,
        "alerts_df": alerts_df,
        "issue_cfg": i_cfg,
        "alert_cfg": a_cfg,
        "risk_weights": r_wts,
    }


def ensure_pipeline_loaded() -> dict[str, Any]:
    """Ensure the pipeline has been run and cached in st.session_state."""
    if "pipeline_state" not in st.session_state:
        if not DEFAULT_DATA_PATH.exists():
            generate_synthetic_reviews(output_path=DEFAULT_DATA_PATH)
        raw_df = pd.read_csv(DEFAULT_DATA_PATH)
        st.session_state["issue_cfg"] = IssueDetectionConfig()
        st.session_state["alert_cfg"] = AlertConfig()
        st.session_state["risk_weights"] = RiskWeights()
        st.session_state["is_synthetic_demo"] = True
        st.session_state["data_source_label"] = f"Synthetic Demo ({len(raw_df):,} reviews)"
        st.session_state["pipeline_state"] = run_full_pipeline(raw_df)
    return st.session_state["pipeline_state"]


def recompute_from_thresholds(
    issue_cfg: IssueDetectionConfig,
    alert_cfg: AlertConfig,
    risk_weights: RiskWeights,
) -> dict[str, Any]:
    """Re-run issue detection, risk scoring, and alerts without re-running VADER/TF-IDF."""
    state = ensure_pipeline_loaded()
    st.session_state["issue_cfg"] = issue_cfg
    st.session_state["alert_cfg"] = alert_cfg
    st.session_state["risk_weights"] = risk_weights

    proc_df = state["processed_df"]
    issue_res = detect_issues(proc_df, config=issue_cfg)
    risk_df = calculate_product_risk(proc_df, issue_res.issues_df, weights=risk_weights)
    alerts_df = generate_alerts(issue_res.issues_df, config=alert_cfg)

    state["issues_df"] = issue_res.issues_df
    state["multi_issue_products"] = issue_res.multi_issue_products
    state["daily_trend"] = issue_res.daily_trend
    state["weekly_trend"] = issue_res.weekly_trend
    state["anomaly_method_note"] = issue_res.anomaly_method_note
    state["reference_date"] = issue_res.reference_date
    state["total_recurring_issues"] = issue_res.total_recurring_issues
    state["total_emerging_issues"] = issue_res.total_emerging_issues
    state["risk_df"] = risk_df
    state["alerts_df"] = alerts_df
    state["issue_cfg"] = issue_cfg
    state["alert_cfg"] = alert_cfg
    state["risk_weights"] = risk_weights
    st.session_state["pipeline_state"] = state
    return state


def get_risk_methodology_note() -> str:
    """Expose the risk methodology disclaimer."""
    return RISK_METHODOLOGY_NOTE
