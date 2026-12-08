"""ReviewPulse AI - Main Streamlit Entry Point."""

from __future__ import annotations

import streamlit as st

from utils import (
    RISK_COLORS,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    get_risk_methodology_note,
    render_kpi_card,
    render_sidebar_brand,
    risk_badge_html,
)

st.set_page_config(
    page_title="ReviewPulse AI | Customer Feedback & Early Warning",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

df = state["processed_df"]
issues_df = state["issues_df"]
risk_df = state["risk_df"]
alerts_df = state["alerts_df"]

st.markdown(
    """
    <div style="padding: 8px 0 18px 0;">
        <h1 style="margin-bottom: 4px;">📡 ReviewPulse AI</h1>
        <p style="color: #94A3B8; font-size: 1.02rem; margin: 0;">
            Intelligent Customer Feedback Monitoring and Early Warning System
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("is_synthetic_demo", True):
    st.markdown(
        """
        <div class="rp-banner-demo">
            <strong>Synthetic Demonstration Data Notice:</strong> The preloaded dataset contains
            5,500 reproducible synthetic appliance reviews with injected product issues and recent-week
            surges to demonstrate early warning detection. Upload your own CSV in <em>Data Management</em> at any time.
        </div>
        """,
        unsafe_allow_html=True,
    )

total_reviews = len(df)
neg_count = int((df["sentiment_label"] == "Negative").sum())
neg_pct = (neg_count / total_reviews * 100.0) if total_reviews else 0.0
high_crit_products = int(risk_df["risk_level"].isin(["High", "Critical"]).sum()) if not risk_df.empty else 0
crit_high_alerts = int(alerts_df["priority"].isin(["High", "Critical"]).sum()) if not alerts_df.empty else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Reviews Analyzed", f"{total_reviews:,}", f"{df['product_id'].nunique()} appliance models")
with c2:
    render_kpi_card("Negative Sentiment", f"{neg_count:,}", f"{neg_pct:.1f}% of all feedback", accent="#EF4444")
with c3:
    render_kpi_card(
        "Emerging Issue Surges",
        f"{state['total_emerging_issues']}",
        f"{state['total_recurring_issues']} total recurring issues",
        accent="#F59E0B",
    )
with c4:
    render_kpi_card(
        "High / Critical Alerts",
        f"{crit_high_alerts}",
        f"{high_crit_products} high-risk products",
        accent="#F97316",
    )

st.markdown("### Priority Early Warnings")
if alerts_df.empty:
    st.success("No active early-warning alerts under current thresholds.")
else:
    top_alerts = alerts_df.head(3)
    for _, al in top_alerts.iterrows():
        color = RISK_COLORS.get(al["priority"], "#38BDF8")
        st.markdown(
            f"""
            <div class="rp-alert-card" style="border-left: 4px solid {color};">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <span style="font-weight:700; font-size:1.02rem; color:#F8FAFC;">
                        {al['product_name']} &mdash; {al['issue_category']}
                    </span>
                    <span>{risk_badge_html(al['priority'])}</span>
                </div>
                <div style="color:#CBD5E1; font-size:0.9rem; margin-bottom:6px;">
                    <strong>Previous Week:</strong> {al['previous_week_count']} &nbsp;|&nbsp;
                    <strong>Current Week:</strong> {al['current_week_count']} &nbsp;|&nbsp;
                    <strong>Change:</strong> {al['pct_change_display']}
                </div>
                <div style="color:#94A3B8; font-size:0.86rem;">
                    {al['recommended_investigation']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("### Platform Modules")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown(
        """
        <div class="rp-section-card">
            <h4>1. Executive Overview</h4>
            <p style="color:#94A3B8; font-size:0.88rem;">
                Fleet-wide sentiment trends, complaint volume velocity, and product risk comparison.
            </p>
        </div>
        <div class="rp-section-card">
            <h4>4. Early Warning Center</h4>
            <p style="color:#94A3B8; font-size:0.88rem;">
                Week-over-week anomaly surges, configurable thresholds, and actionable investigation cards.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        """
        <div class="rp-section-card">
            <h4>2. Product Intelligence</h4>
            <p style="color:#94A3B8; font-size:0.88rem;">
                Model-level health scores, explainable risk factor breakdowns, and deterministic insights.
            </p>
        </div>
        <div class="rp-section-card">
            <h4>5. Review Explorer</h4>
            <p style="color:#94A3B8; font-size:0.88rem;">
                Searchable review inspector showing VADER scores, aspect tags, and K-Means clusters.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        """
        <div class="rp-section-card">
            <h4>3. Issue Detection</h4>
            <p style="color:#94A3B8; font-size:0.88rem;">
                Recurring problem tracking, multi-issue products, and TF-IDF + K-Means issue clusters.
            </p>
        </div>
        <div class="rp-section-card">
            <h4>6. Data Management</h4>
            <p style="color:#94A3B8; font-size:0.88rem;">
                Upload custom CSVs, validate schemas, re-run NLP pipelines, and export processed datasets.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.caption(get_risk_methodology_note())
