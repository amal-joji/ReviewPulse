"""Deterministic Extractive & Template-Based AI Insight Generator for ReviewPulse AI.

Generates structured, auditable intelligence cards for both detected product issues
and unsupervised TF-IDF + K-Means complaint clusters using:
- TF-IDF centroid cosine similarity for extractive representative review selection
- Keyword extraction and aspect aggregation
- Structured business templates

Note: Fully local and API-independent (does not use an external LLM or GPT).
Never fabricates complaint details or statistics.
"""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from alert_engine import _get_recommendation

STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "after",
    "every", "our", "very", "was", "are", "not", "but", "when", "out", "into",
    "about", "they", "had", "has", "all", "too", "just", "than", "even",
}

CUSTOMER_IMPACT_MAP: dict[str, str] = {
    "Leakage": "Potential property water damage, floor slip hazards, and forced appliance shutoff.",
    "Cooling": "Risk of food spoilage (refrigerators) or thermal discomfort and elevated energy draw (ACs).",
    "Heating": "Uneven meal preparation, extended cooking times, and customer dissatisfaction.",
    "Noise": "Household disruption, perceived mechanical instability, and potential early-return risk.",
    "Delivery": "Damaged-on-arrival units, missed installation windows, and elevated reverse-logistics cost.",
    "Installation": "Delayed appliance usability, extra out-of-pocket parts cost, and setup frustration.",
    "Customer Support": "Prolonged downtime, unresolved warranty claims, and brand trust erosion.",
    "Durability": "Premature product failure within months of purchase and higher warranty replacement costs.",
    "Product Quality": "Perceived low build quality, cosmetic or structural defects, and negative word-of-mouth.",
    "Performance": "Sub-par daily utility and failure to meet advertised appliance specifications.",
}


def _extract_top_terms(texts: pd.Series, top_n: int = 5) -> list[str]:
    counts: Counter[str] = Counter()
    for t in texts.dropna().astype(str):
        tokens = re.findall(r"[a-z]{4,}", t.lower())
        for tok in tokens:
            if tok not in STOPWORDS:
                counts[tok] += 1
    return [word for word, _ in counts.most_common(top_n)]


def _extractive_representative_reviews(sub_df: pd.DataFrame, top_n: int = 4) -> pd.DataFrame:
    """Select the most representative original reviews using TF-IDF centroid cosine similarity."""
    if sub_df.empty:
        return sub_df
    cols = ["review_id", "review_date", "product_name", "customer_rating", "sentiment_label", "review_text"]
    avail_cols = [c for c in cols if c in sub_df.columns]
    if len(sub_df) <= top_n:
        return sub_df.sort_values("review_date", ascending=False)[avail_cols]

    texts = sub_df["clean_text"].fillna("").astype(str)
    if (texts.str.len() > 0).sum() < 2:
        return sub_df.sort_values("review_date", ascending=False).head(top_n)[avail_cols]

    vec = TfidfVectorizer(stop_words="english", max_features=300)
    mat = vec.fit_transform(texts)
    centroid = np.asarray(mat.mean(axis=0))
    sims = cosine_similarity(mat, centroid).ravel()
    ranked = sub_df.assign(_rep_sim=sims).sort_values("_rep_sim", ascending=False).head(top_n)
    return ranked[avail_cols]


def generate_product_insights(
    df: pd.DataFrame,
    issues_df: pd.DataFrame,
    product_id: str | None = None,
    risk_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Generate structured, evidence-backed AI Insights for detected product issues."""
    if df is None or df.empty or issues_df is None or issues_df.empty:
        return []

    target_issues = issues_df.copy()
    if product_id is not None:
        target_issues = target_issues[target_issues["product_id"] == product_id]

    risk_lookup: dict[str, str] = {}
    if risk_df is not None and not risk_df.empty:
        risk_lookup = dict(zip(risk_df["product_id"], risk_df["risk_level"]))

    insights: list[dict[str, Any]] = []
    for _, row in target_issues.iterrows():
        pid = row["product_id"]
        issue = row["issue_category"]
        sub = df[(df["product_id"] == pid) & (df["primary_issue"] == issue) & (df["is_complaint"])]
        if sub.empty:
            continue

        top_terms = _extract_top_terms(sub["clean_text"], top_n=5)
        all_aspects = sorted(
            {
                part.strip()
                for asp_str in sub["detected_aspects"].dropna()
                for part in str(asp_str).split("|")
                if part.strip() and part.strip() != "None"
            }
        )

        cur_cnt = int(row["current_week_count"])
        prev_cnt = int(row["previous_week_count"])
        if cur_cnt > prev_cnt:
            trend_text = f"Increasing ({prev_cnt} -> {cur_cnt} complaints WoW, {row['wow_display']})"
        elif cur_cnt < prev_cnt:
            trend_text = f"Decreasing ({prev_cnt} -> {cur_cnt} complaints WoW, {row['wow_display']})"
        else:
            trend_text = f"Stable ({cur_cnt} complaints/week)"

        prod_total = max(1, int((df["product_id"] == pid).sum()))
        share_pct = round((int(row["total_complaints"]) / prod_total) * 100.0, 1)
        impact = CUSTOMER_IMPACT_MAP.get(
            str(issue),
            "Reduced customer satisfaction and increased likelihood of product returns or support tickets.",
        )
        rec = _get_recommendation(str(issue), str(row["product_category"]))

        supporting = _extractive_representative_reviews(sub, top_n=4)
        lead_quote = str(supporting.iloc[0]["review_text"]) if not supporting.empty else ""

        start_d = row.get("evidence_start_date", str(sub["review_date"].min().date()))
        end_d = row.get("evidence_end_date", str(sub["review_date"].max().date()))
        date_range = f"{start_d} to {end_d}"

        z_val = float(row.get("rolling_z_score", 0.0))
        prioritization_why = (
            f"Prioritized as {row['priority']} ({row.get('issue_status', 'Recurring')}) because "
            f"{row['total_complaints']} complaints ({row['negative_share']*100:.0f}% negative, avg rating "
            f"{row['avg_rating']:.1f}/5.0) were recorded with current-week count {cur_cnt} "
            f"(WoW: {row['wow_display']}, rolling z-score: {z_val:+.2f})."
        )

        summary = (
            f"Observed Evidence: Customers reviewing {row['product_name']} consistently report {issue.lower()} "
            f"concerns (key terms: {', '.join(top_terms) if top_terms else 'general dissatisfaction'}). "
            f"This accounts for {row['total_complaints']} complaints ({share_pct}% of {row['product_name']} reviews). "
            f"Representative feedback: \"{lead_quote}\""
        )

        insights.append(
            {
                "issue_title": f"{row['product_name']} — {issue}",
                "product_id": pid,
                "product_name": row["product_name"],
                "product_category": row["product_category"],
                "issue_category": issue,
                "issue_status": row.get("issue_status", "Recurring"),
                "severity": row["severity"],
                "priority": row["priority"],
                "risk_level": risk_lookup.get(pid, row["priority"]),
                "is_emerging": bool(row["is_emerging"]),
                "total_complaints": int(row["total_complaints"]),
                "trend_text": trend_text,
                "affected_aspects": all_aspects,
                "top_terms": top_terms,
                "customer_impact": impact,
                "recommended_investigation": rec,
                "prioritization_explanation": prioritization_why,
                "evidence_date_range": date_range,
                "summary": summary,
                "supporting_reviews": supporting,
            }
        )

    return insights


def generate_cluster_insights(
    df: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    representatives: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Generate structured extractive summaries for each unsupervised complaint cluster."""
    if df is None or df.empty or cluster_summary is None or cluster_summary.empty:
        return []

    rep_map = representatives or {}
    results: list[dict[str, Any]] = []

    for _, crow in cluster_summary.iterrows():
        clabel = str(crow["cluster_label"])
        sub = df[df["cluster_label"] == clabel]
        if sub.empty:
            continue

        total_c = int(len(sub))
        neg_pct = round(float((sub["sentiment_label"] == "Negative").mean()) * 100.0, 1)
        top_prods = sub["product_name"].value_counts().head(3)
        prod_str = ", ".join(f"{p} ({c})" for p, c in top_prods.items())

        # Temporal trend inside cluster (last 7 days vs prior 7 days)
        max_dt = sub["review_date"].max()
        cur_w = int((sub["review_date"] >= max_dt - timedelta(days=6)).sum()) if pd.notna(max_dt) else 0
        prev_w = int(
            (
                (sub["review_date"] >= max_dt - timedelta(days=13))
                & (sub["review_date"] < max_dt - timedelta(days=6))
            ).sum()
        ) if pd.notna(max_dt) else 0
        if cur_w > prev_w:
            trend = f"Increasing ({prev_w} -> {cur_w} in latest 7 days)"
        elif cur_w < prev_w:
            trend = f"Decreasing ({prev_w} -> {cur_w} in latest 7 days)"
        else:
            trend = f"Stable ({cur_w} in latest 7 days)"

        mode_issue = sub["primary_issue"].mode().iloc[0] if not sub["primary_issue"].mode().empty else "Product Quality"
        mode_cat = sub["product_category"].mode().iloc[0] if not sub["product_category"].mode().empty else "_default"
        impact = CUSTOMER_IMPACT_MAP.get(mode_issue, "Impacts customer satisfaction and product reliability.")
        rec = _get_recommendation(str(mode_issue), str(mode_cat))

        rep_list = rep_map.get(clabel, [])
        if rep_list:
            supporting_df = pd.DataFrame(rep_list)
        else:
            supporting_df = _extractive_representative_reviews(sub, top_n=4)

        date_range = (
            f"{sub['review_date'].min().date()} to {sub['review_date'].max().date()}"
            if sub["review_date"].notna().any()
            else "N/A"
        )

        summary = (
            f"Cluster '{clabel}' groups {total_c} reviews ({neg_pct}% negative sentiment) sharing "
            f"TF-IDF terms [{crow['top_keywords']}]. Primarily affects: {prod_str}."
        )

        results.append(
            {
                "cluster_label": clabel,
                "review_count": total_c,
                "negative_pct": neg_pct,
                "affected_products": prod_str,
                "trend_text": trend,
                "customer_impact": impact,
                "recommended_investigation": rec,
                "evidence_date_range": date_range,
                "summary": summary,
                "supporting_reviews": supporting_df,
            }
        )

    return results
