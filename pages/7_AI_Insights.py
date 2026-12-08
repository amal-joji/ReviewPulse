"""Page 7: AI Insights — Evidence-Backed Business Intelligence."""

from __future__ import annotations

import streamlit as st

from insights_engine import generate_cluster_insights, generate_product_insights
from utils import (
    RISK_COLORS,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    render_sidebar_brand,
    risk_badge_html,
)

st.set_page_config(page_title="AI Insights | ReviewPulse AI", page_icon="🧠", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

df = state["processed_df"]
issues_df = state["issues_df"]
risk_df = state["risk_df"]
cluster_summary = state["cluster_summary"]
cluster_reps = state.get("cluster_representatives", {})

st.title("🧠 AI Insights — Evidence-Backed Business Intelligence")
st.caption(
    "Local, API-independent extractive summarization (TF-IDF centroid centrality + keyword extraction + structured templates). "
    "All statistics and quotes are traced directly to underlying customer reviews."
)

tab_issues, tab_clusters = st.tabs(["📌 Product & Issue Insights", "🗂️ Unsupervised Cluster Summaries"])

with tab_issues:
    all_insights = generate_product_insights(df, issues_df, risk_df=risk_df)
    if not all_insights:
        st.info("No recurring or emerging issue insights available for the active dataset.")
    else:
        f1, f2 = st.columns(2)
        prods = ["All Products"] + sorted({i["product_name"] for i in all_insights})
        statuses = ["All Statuses"] + sorted({i["issue_status"] for i in all_insights})
        with f1:
            sel_prod = st.selectbox("Filter by Product", prods)
        with f2:
            sel_status = st.selectbox("Filter by Issue Classification", statuses)

        filtered_ins = [
            i for i in all_insights
            if (sel_prod == "All Products" or i["product_name"] == sel_prod)
            and (sel_status == "All Statuses" or i["issue_status"] == sel_status)
        ]

        st.markdown(f"**Showing {len(filtered_ins)} prioritized issue insight(s):**")
        for ins in filtered_ins:
            color = RISK_COLORS.get(ins["risk_level"], "#38BDF8")
            st.markdown(
                f"""
                <div class="rp-alert-card" style="border-left: 5px solid {color};">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-size:1.08rem; font-weight:700; color:#F8FAFC;">
                            ISSUE SUMMARY: {ins['issue_title']}
                        </span>
                        <span>
                            Risk: {risk_badge_html(ins['risk_level'])} &nbsp;
                            <span class="rp-badge" style="background:rgba(56,189,248,0.15); color:#38BDF8;">{ins['issue_status']}</span>
                        </span>
                    </div>
                    <div style="color:#CBD5E1; font-size:0.88rem; margin-bottom:8px;">
                        <strong>Affected Product:</strong> {ins['product_name']} ({ins['product_category']}) &nbsp;|&nbsp;
                        <strong>Complaints:</strong> {ins['total_complaints']} &nbsp;|&nbsp;
                        <strong>Trend:</strong> {ins['trend_text']} &nbsp;|&nbsp;
                        <strong>Evidence Window:</strong> {ins['evidence_date_range']}
                    </div>
                    <p style="color:#E2E8F0; font-size:0.92rem; margin-bottom:6px;">{ins['summary']}</p>
                    <p style="color:#FCA5A5; font-size:0.88rem; margin-bottom:4px;"><strong>CUSTOMER IMPACT:</strong> {ins['customer_impact']}</p>
                    <p style="color:#BAE6FD; font-size:0.88rem; margin-bottom:4px;"><strong>RECOMMENDED INVESTIGATION:</strong> {ins['recommended_investigation']}</p>
                    <p style="color:#94A3B8; font-size:0.84rem; margin-bottom:0;"><strong>WHY PRIORITIZED:</strong> {ins['prioritization_explanation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Inspect Supporting Evidence ({len(ins['supporting_reviews'])} representative reviews)"):
                st.dataframe(ins["supporting_reviews"], use_container_width=True, hide_index=True)

with tab_clusters:
    cluster_ins = generate_cluster_insights(df, cluster_summary, representatives=cluster_reps)
    if not cluster_ins:
        st.info("No unsupervised cluster summaries available.")
    else:
        for cins in cluster_ins:
            st.markdown(
                f"""
                <div class="rp-section-card">
                    <h4 style="margin-bottom:6px;">{cins['cluster_label']}</h4>
                    <div style="color:#CBD5E1; font-size:0.86rem; margin-bottom:8px;">
                        <strong>Reviews:</strong> {cins['review_count']} &nbsp;|&nbsp;
                        <strong>Negative Share:</strong> {cins['negative_pct']}% &nbsp;|&nbsp;
                        <strong>Trend:</strong> {cins['trend_text']} &nbsp;|&nbsp;
                        <strong>Date Range:</strong> {cins['evidence_date_range']}
                    </div>
                    <p style="color:#E2E8F0; font-size:0.9rem; margin-bottom:6px;">{cins['summary']}</p>
                    <p style="color:#FCA5A5; font-size:0.86rem; margin-bottom:4px;"><strong>CUSTOMER IMPACT:</strong> {cins['customer_impact']}</p>
                    <p style="color:#BAE6FD; font-size:0.86rem; margin-bottom:0;"><strong>RECOMMENDED INVESTIGATION:</strong> {cins['recommended_investigation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Supporting Reviews for '{cins['cluster_label']}'"):
                st.dataframe(cins["supporting_reviews"], use_container_width=True, hide_index=True)
