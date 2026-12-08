"""Page 2: Product Intelligence Dashboard."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from insights_engine import generate_product_insights
from utils import (
    RISK_COLORS,
    SENTIMENT_COLORS,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    get_risk_methodology_note,
    render_kpi_card,
    render_sidebar_brand,
    risk_badge_html,
    style_plotly_fig,
)

st.set_page_config(page_title="Product Intelligence | ReviewPulse AI", page_icon="🔍", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

df = state["processed_df"]
risk_df = state["risk_df"]
issues_df = state["issues_df"]

st.title("🔍 Product Intelligence")
st.caption("Deep-dive model health, risk factor decomposition, issue trends, and supporting reviews.")

if df.empty or risk_df.empty:
    st.warning("No product data available.")
    st.stop()

product_options = risk_df["product_name"].tolist()
selected_name = st.selectbox("Select Product Model", product_options, index=0)

prod_risk = risk_df[risk_df["product_name"] == selected_name].iloc[0]
prod_id = prod_risk["product_id"]
prod_df = df[df["product_id"] == prod_id].copy()
prod_issues = issues_df[issues_df["product_id"] == prod_id].copy()

st.markdown(
    f"### {selected_name} ({prod_risk['product_category']}) &nbsp; {risk_badge_html(prod_risk['risk_level'])}",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Product Health Score", f"{prod_risk['health_score']}/100", "Higher is healthier", accent="#10B981")
with k2:
    render_kpi_card(
        "Risk Prioritization Score",
        f"{prod_risk['risk_score']}/100",
        f"Top driver: {prod_risk['top_risk_driver']}",
        accent=RISK_COLORS.get(prod_risk["risk_level"], "#38BDF8"),
    )
with k3:
    render_kpi_card("Total Reviews", f"{prod_risk['total_reviews']:,}", f"Avg Rating: {prod_risk['avg_rating']}/5.0")
with k4:
    render_kpi_card(
        "Complaint Rate",
        f"{prod_risk['complaint_rate_pct']}%",
        f"{prod_risk['complaint_count']:,} complaints ({prod_risk['negative_pct']}% negative)",
        accent="#EF4444",
    )

col1, col2 = st.columns(2)
with col1:
    sent_df = prod_df["sentiment_label"].value_counts().reset_index()
    sent_df.columns = ["Sentiment", "Count"]
    fig_s = px.pie(sent_df, names="Sentiment", values="Count", hole=0.55, color="Sentiment", color_discrete_map=SENTIMENT_COLORS)
    st.plotly_chart(style_plotly_fig(fig_s, f"{selected_name} Sentiment Breakdown"), use_container_width=True)

with col2:
    factors = ["Complaint Frequency", "Negative Sentiment", "Issue Severity", "Recent Growth"]
    scores = [
        prod_risk["freq_score"],
        prod_risk["neg_score"],
        prod_risk["sev_score"],
        prod_risk["growth_score"],
    ]
    fig_f = go.Figure(
        go.Bar(
            x=scores,
            y=factors,
            orientation="h",
            marker_color=["#38BDF8", "#EF4444", "#F97316", "#F59E0B"],
        )
    )
    fig_f.update_layout(xaxis_range=[0, 100])
    st.plotly_chart(style_plotly_fig(fig_f, "Risk Score Contributing Factors (0-100 each)"), use_container_width=True)

st.caption(get_risk_methodology_note())

st.markdown("### Historical Issue Trends")
prod_complaints = prod_df[prod_df["is_complaint"] & (prod_df["primary_issue"] != "No Issue / Positive")].copy()
if prod_complaints.empty:
    st.info("No complaints recorded for this product.")
else:
    weekly_issues = (
        prod_complaints.assign(week=prod_complaints["review_date"].dt.to_period("W").apply(lambda p: p.start_time))
        .groupby(["week", "primary_issue"])
        .size()
        .reset_index(name="Complaints")
    )
    fig_trend = px.line(weekly_issues, x="week", y="Complaints", color="primary_issue", markers=True)
    st.plotly_chart(style_plotly_fig(fig_trend, f"Weekly Complaint Trends — {selected_name}"), use_container_width=True)

st.markdown("### Evidence-Based Customer Insights")
insights = generate_product_insights(df, issues_df, product_id=prod_id)
if not insights:
    st.info("No recurring issue insights generated for this model yet.")
else:
    for ins in insights:
        with st.expander(
            f"{ins['issue_category']} — {ins['total_complaints']} complaints | {ins['severity']} Severity | {ins['trend_text']}",
            expanded=bool(ins["is_emerging"]),
        ):
            st.write(ins["summary"])
            st.markdown("**Supporting Customer Reviews:**")
            st.dataframe(ins["supporting_reviews"], use_container_width=True, hide_index=True)

st.markdown("### Recent Customer Reviews for This Model")
st.dataframe(
    prod_df.sort_values("review_date", ascending=False)[
        ["review_id", "review_date", "customer_rating", "sentiment_label", "primary_issue", "detected_aspects", "review_text"]
    ].head(50),
    use_container_width=True,
    hide_index=True,
)
