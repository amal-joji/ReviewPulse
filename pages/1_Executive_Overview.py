"""Page 1: Executive Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from issue_detector import detect_issues
from risk_engine import calculate_product_risk
from utils import (
    RISK_COLORS,
    SENTIMENT_COLORS,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    get_risk_methodology_note,
    render_kpi_card,
    render_sidebar_brand,
    style_plotly_fig,
)

st.set_page_config(page_title="Executive Overview | ReviewPulse AI", page_icon="📊", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

df = state["processed_df"].copy()

st.title("📊 Executive Overview")
st.caption("Fleet-wide customer feedback health, sentiment dynamics, and product risk prioritization.")

# Interactive Filters
f1, f2, f3 = st.columns([2, 2, 1])
categories = sorted(df["product_category"].dropna().unique().tolist())
with f1:
    selected_cats = st.multiselect("Product Categories", categories, default=categories)
with f2:
    min_date = df["review_date"].min().date()
    max_date = df["review_date"].max().date()
    date_range = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
with f3:
    verified_only = st.checkbox("Verified Purchases Only", value=False)

filtered = df[df["product_category"].isin(selected_cats)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = filtered[(filtered["review_date"] >= start_d) & (filtered["review_date"] <= end_d)]
if verified_only:
    filtered = filtered[filtered["verified_purchase"]]

if filtered.empty:
    st.warning("No reviews match the selected filters. Adjust your filter criteria.")
    st.stop()

# Recompute filtered issues & risk so every chart & KPI reflects selected filters
f_issue_res = detect_issues(filtered, config=state["issue_cfg"])
f_risk_df = calculate_product_risk(filtered, f_issue_res.issues_df, weights=state["risk_weights"])

total_rev = len(filtered)
pos_cnt = int((filtered["sentiment_label"] == "Positive").sum())
neg_cnt = int((filtered["sentiment_label"] == "Negative").sum())
neu_cnt = int((filtered["sentiment_label"] == "Neutral").sum())
high_risk_cnt = int(f_risk_df["risk_level"].isin(["High", "Critical"]).sum()) if not f_risk_df.empty else 0

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Reviews", f"{total_rev:,}", "Filtered scope")
with k2:
    render_kpi_card("Positive", f"{pos_cnt:,}", f"{pos_cnt/total_rev*100:.1f}%", accent="#10B981")
with k3:
    render_kpi_card("Negative", f"{neg_cnt:,}", f"{neg_cnt/total_rev*100:.1f}%", accent="#EF4444")
with k4:
    render_kpi_card(
        "Recurring / Emerging",
        f"{f_issue_res.total_recurring_issues} / {f_issue_res.total_emerging_issues}",
        "Recurring / Emerging issues",
        accent="#F59E0B",
    )
with k5:
    render_kpi_card("High-Risk Products", f"{high_risk_cnt}", "High or Critical risk", accent="#F97316")

st.markdown("---")

c1, c2 = st.columns(2)
with c1:
    sent_counts = filtered["sentiment_label"].value_counts().reset_index()
    sent_counts.columns = ["Sentiment", "Count"]
    fig_sent = px.pie(
        sent_counts,
        names="Sentiment",
        values="Count",
        hole=0.55,
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
    )
    st.plotly_chart(style_plotly_fig(fig_sent, "Sentiment Distribution"), use_container_width=True)

with c2:
    weekly = (
        filtered.assign(week=filtered["review_date"].dt.to_period("W").apply(lambda p: p.start_time))
        .groupby(["week", "sentiment_label"])
        .size()
        .reset_index(name="Reviews")
    )
    fig_time = px.line(
        weekly,
        x="week",
        y="Reviews",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        markers=True,
    )
    st.plotly_chart(style_plotly_fig(fig_time, "Weekly Review Volume by Sentiment"), use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    complaints = filtered[filtered["is_complaint"] & (filtered["primary_issue"] != "No Issue / Positive")]
    if complaints.empty:
        st.info("No complaints in the selected filter range.")
    else:
        issue_counts = complaints["primary_issue"].value_counts().head(10).reset_index()
        issue_counts.columns = ["Issue Category", "Complaints"]
        fig_cat = px.bar(
            issue_counts.sort_values("Complaints", ascending=True),
            x="Complaints",
            y="Issue Category",
            orientation="h",
            color="Complaints",
            color_continuous_scale="Blues",
        )
        fig_cat.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_cat, "Most Reported Complaint Categories"), use_container_width=True)

with c4:
    if not f_risk_df.empty:
        fig_risk = px.bar(
            f_risk_df.sort_values("risk_score", ascending=True),
            x="risk_score",
            y="product_name",
            orientation="h",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            hover_data=["complaint_count", "negative_pct", "top_risk_driver"],
        )
        fig_risk.update_layout(xaxis_range=[0, 100])
        st.plotly_chart(style_plotly_fig(fig_risk, "Product-Wise Risk Score Comparison (0-100)"), use_container_width=True)

st.caption(get_risk_methodology_note())
