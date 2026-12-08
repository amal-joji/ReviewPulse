"""Page 3: Recurring Issue Detection, Heatmaps & Unsupervised Clustering."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from issue_detector import detect_issues
from nlp_engine import NLPEngine
from utils import (
    RISK_COLORS,
    SENTIMENT_COLORS,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    render_kpi_card,
    render_sidebar_brand,
    style_plotly_fig,
)

st.set_page_config(page_title="Issue Detection | ReviewPulse AI", page_icon="🔎", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

df = state["processed_df"].copy()

st.title("🔎 Recurring Issue Detection & Unsupervised Clustering")
st.caption("Tracks recurring defects, product-issue heatmaps, temporal frequency, and TF-IDF + K-Means clusters.")

# Filters
f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
cats = sorted(df["product_category"].dropna().unique().tolist())
with f1:
    sel_cats = st.multiselect("Category", cats, default=cats)
prods = sorted(df[df["product_category"].isin(sel_cats)]["product_name"].dropna().unique().tolist())
with f2:
    sel_prods = st.multiselect("Product", prods, default=prods)
with f3:
    min_d, max_d = df["review_date"].min().date(), df["review_date"].max().date()
    date_rng = st.date_input("Time Window", value=(min_d, max_d), min_value=min_d, max_value=max_d)
with f4:
    only_recurring = st.checkbox("Recurring Only", value=False)

filtered = df[df["product_category"].isin(sel_cats) & df["product_name"].isin(sel_prods)]
if isinstance(date_rng, tuple) and len(date_rng) == 2:
    filtered = filtered[
        (filtered["review_date"] >= pd.Timestamp(date_rng[0]))
        & (filtered["review_date"] <= pd.Timestamp(date_rng[1]))
    ]

if filtered.empty:
    st.warning("No reviews match the selected filters.")
    st.stop()

det_res = detect_issues(filtered, config=state["issue_cfg"])
issues_df = det_res.issues_df
if only_recurring and not issues_df.empty:
    issues_df = issues_df[issues_df["is_recurring"]]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Detected Issue Groups", f"{len(issues_df)}", "Product x Issue pairs")
with k2:
    render_kpi_card("Recurring Issues", f"{det_res.total_recurring_issues}", "Above volume threshold", accent="#F59E0B")
with k3:
    render_kpi_card("Emerging Surges", f"{det_res.total_emerging_issues}", det_res.anomaly_method_note[:38], accent="#EF4444")
with k4:
    render_kpi_card("Multi-Issue Products", f"{len(det_res.multi_issue_products)}", ">= 2 active issues", accent="#F97316")

if not issues_df.empty:
    c1, c2 = st.columns(2)
    with c1:
        top_iss = issues_df.head(12).copy()
        top_iss["label"] = top_iss["product_name"] + " — " + top_iss["issue_category"]
        fig_freq = px.bar(
            top_iss.sort_values("total_complaints", ascending=True),
            x="total_complaints",
            y="label",
            orientation="h",
            color="severity",
            color_discrete_map=RISK_COLORS,
            hover_data=["current_week_count", "previous_week_count", "wow_display", "issue_status"],
        )
        st.plotly_chart(style_plotly_fig(fig_freq, "Top Recurring Issues by Volume & Severity"), use_container_width=True)

    with c2:
        # Product-wise Issue Heatmap
        heat_pivot = (
            issues_df.pivot_table(
                index="product_name",
                columns="issue_category",
                values="total_complaints",
                aggfunc="sum",
                fill_value=0,
            )
        )
        fig_heat = px.imshow(
            heat_pivot,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlOrRd",
            labels=dict(x="Issue Category", y="Product", color="Complaints"),
        )
        st.plotly_chart(style_plotly_fig(fig_heat, "Product-Wise Issue Heatmap"), use_container_width=True)

    # Complaint frequency over time (Daily / Weekly toggle)
    granularity = st.radio("Complaint Frequency Granularity", ["Weekly", "Daily"], horizontal=True)
    trend_src = det_res.weekly_trend if granularity == "Weekly" else det_res.daily_trend
    if not trend_src.empty:
        agg_time = trend_src.groupby(["period", "issue_category"], as_index=False)["complaints"].sum()
        fig_time = px.line(agg_time, x="period", y="complaints", color="issue_category", markers=(granularity == "Weekly"))
        st.plotly_chart(style_plotly_fig(fig_time, f"{granularity} Complaint Frequency Over Time"), use_container_width=True)

    st.markdown("### Detected Product & Issue Matrix")
    display_cols = [
        "product_name", "product_category", "issue_category", "issue_status",
        "total_complaints", "previous_week_count", "current_week_count",
        "rolling_4wk_mean", "rolling_z_score", "wow_display",
        "severity", "priority", "is_iforest_anomaly",
    ]
    st.dataframe(issues_df[display_cols], use_container_width=True, hide_index=True)

if not det_res.multi_issue_products.empty:
    st.markdown("### Products Experiencing Multiple Simultaneous Issues")
    st.dataframe(det_res.multi_issue_products, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("### Unsupervised Review Clustering (TF-IDF + K-Means + Cosine Similarity)")
st.info(
    "Methodology Note: TF-IDF vectorization and K-Means identify textual similarity across reviews. "
    "Human-readable cluster names are generated separately from top TF-IDF terms and domain aspect lexicons.",
    icon="🧠",
)

cl_c1, cl_c2 = st.columns([2, 1])
with cl_c1:
    n_clusters = st.slider("Number of Clusters (k)", min_value=2, max_value=12, value=8, step=1)
with cl_c2:
    neg_only = st.checkbox("Cluster Negative / Complaint Reviews Only", value=True)

nlp_engine = NLPEngine(n_clusters=n_clusters)
cl_out = nlp_engine.cluster_reviews(filtered, n_clusters=n_clusters, negative_only=neg_only)
cluster_summary = cl_out["cluster_summary"]
cluster_reps = cl_out["representatives"]

if cl_out["warning"]:
    st.warning(cl_out["warning"])

if cluster_summary.empty:
    st.info("Insufficient review volume in the current filter selection to form clusters.")
else:
    c3, c4 = st.columns(2)
    with c3:
        fig_cl = px.bar(
            cluster_summary.sort_values("review_count", ascending=True),
            x="review_count",
            y="cluster_label",
            orientation="h",
            color="avg_similarity",
            color_continuous_scale="Teal",
            hover_data=["top_keywords", "affected_products"],
        )
        st.plotly_chart(style_plotly_fig(fig_cl, "Complaint Cluster Distribution"), use_container_width=True)

    with c4:
        sent_melt = cluster_summary.melt(
            id_vars=["cluster_label"],
            value_vars=["negative_count", "neutral_count", "positive_count"],
            var_name="Sentiment",
            value_name="Count",
        )
        sent_melt["Sentiment"] = sent_melt["Sentiment"].replace(
            {"negative_count": "Negative", "neutral_count": "Neutral", "positive_count": "Positive"}
        )
        fig_csent = px.bar(
            sent_melt,
            x="cluster_label",
            y="Count",
            color="Sentiment",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS,
        )
        st.plotly_chart(style_plotly_fig(fig_csent, "Cluster-Level Sentiment Distribution"), use_container_width=True)

    st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

    st.markdown("#### Inspect Individual Cluster")
    sel_cluster = st.selectbox("Select Cluster to Inspect", cluster_summary["cluster_label"].tolist())
    reps = cluster_reps.get(sel_cluster, [])
    if reps:
        st.markdown("**Most Representative Customer Reviews (ranked by cosine similarity to cluster centroid):**")
        rep_df = pd.DataFrame(reps).rename(columns={"_sim": "cosine_similarity"})
        rep_df["cosine_similarity"] = rep_df["cosine_similarity"].round(3)
        st.dataframe(rep_df, use_container_width=True, hide_index=True)
