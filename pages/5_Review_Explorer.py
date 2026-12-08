"""Page 5: Customer Review Explorer."""

from __future__ import annotations

import json

import streamlit as st

from utils import (
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    render_sidebar_brand,
)

st.set_page_config(page_title="Review Explorer | ReviewPulse AI", page_icon="💬", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

df = state["processed_df"].copy()

st.title("💬 Customer Review Explorer")
st.caption("Search, filter, and inspect individual reviews alongside VADER sentiment, aspect tags, and clusters.")

c1, c2, c3, c4 = st.columns([2, 1.5, 1.2, 1.5])
with c1:
    query = st.text_input("Search Review Text or ID", placeholder="e.g., leakage, compressor, REV-00123")
with c2:
    prod_opts = ["All Products"] + sorted(df["product_name"].dropna().unique().tolist())
    sel_prod = st.selectbox("Product", prod_opts)
with c3:
    sent_opts = ["All", "Positive", "Negative", "Neutral"]
    sel_sent = st.selectbox("Sentiment", sent_opts)
with c4:
    iss_opts = ["All Issues"] + sorted(df["primary_issue"].dropna().unique().tolist())
    sel_issue = st.selectbox("Issue Category", iss_opts)

c5, c6 = st.columns([2, 1])
with c5:
    sel_ratings = st.multiselect("Customer Rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
with c6:
    sort_order = st.selectbox("Sort by Date", ["Newest First", "Oldest First"])

filtered = df[df["customer_rating"].isin(sel_ratings)]
if sel_prod != "All Products":
    filtered = filtered[filtered["product_name"] == sel_prod]
if sel_sent != "All":
    filtered = filtered[filtered["sentiment_label"] == sel_sent]
if sel_issue != "All Issues":
    filtered = filtered[filtered["primary_issue"] == sel_issue]
if query.strip():
    q = query.strip().lower()
    filtered = filtered[
        filtered["review_text"].str.lower().str.contains(q, na=False)
        | filtered["review_id"].str.lower().str.contains(q, na=False)
    ]

filtered = filtered.sort_values("review_date", ascending=(sort_order == "Oldest First"))

st.markdown(f"**Matching Reviews:** {len(filtered):,}")

if filtered.empty:
    st.info("No reviews match the current search and filters.")
    st.stop()

display_df = filtered.head(200)[
    [
        "review_id", "review_date", "product_name", "customer_rating",
        "sentiment_label", "sentiment_compound", "primary_issue",
        "detected_aspects", "cluster_label", "review_text",
    ]
]
st.dataframe(display_df, use_container_width=True, hide_index=True)

st.markdown("### Inspect Individual Review NLP Classification")
inspect_id = st.selectbox("Select Review ID to Inspect", display_df["review_id"].tolist())
row = filtered[filtered["review_id"] == inspect_id].iloc[0]

col_l, col_r = st.columns([2, 1])
with col_l:
    st.markdown(f"**Original Review ({row['review_id']} — {row['product_name']}):**")
    st.info(row["review_text"])
    st.markdown(f"**Preprocessed Text:** `{row['clean_text']}`")
with col_r:
    st.markdown("**NLP Output:**")
    st.write(f"- **Sentiment:** {row['sentiment_label']} (compound: `{row['sentiment_compound']}`)")
    st.write(f"- **Primary Issue:** `{row['primary_issue']}`")
    st.write(f"- **Detected Aspects:** `{row['detected_aspects']}`")
    st.write(f"- **Cluster Label:** `{row['cluster_label']}`")
    try:
        asp_map = json.loads(row["aspect_sentiments_json"])
    except Exception:
        asp_map = {}
    if asp_map:
        st.write("- **Aspect Sentiments:**", asp_map)
