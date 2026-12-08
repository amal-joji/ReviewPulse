"""Modular NLP Processing Engine for ReviewPulse AI.

Implements:
A. Text preprocessing (lowercasing, punctuation cleanup, whitespace normalization,
   duplicate detection, missing-value handling)
B. VADER sentiment analysis (Positive / Negative / Neutral + compound score)
C. Multi-aspect issue extraction & aspect-level sentiment
D. TF-IDF text vectorization
E. K-Means complaint clustering with business-readable issue labels
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Leakage": [
        "leak", "leaks", "leaked", "leaking", "leakage", "puddle", "flood", "flooded", "gasket",
        "seal", "inlet valve", "drain", "drainage", "standing water", "water pooling",
        "clogged", "drain pump", "dripping",
    ],
    "Noise": [
        "noise", "noisy", "loud", "loudly", "vibration", "vibrating", "shakes",
        "shaking", "banging", "rattling", "thumping", "hum", "humming", "buzzing",
        "clunk", "deafening", "knocking",
    ],
    "Cooling": [
        "cooling", "cool", "cold air", "lukewarm", "freezer", "fridge", "frost",
        "melted", "spoiled", "temperature", "compressor", "refrigerant", "airflow",
        "warm", "ice maker",
    ],
    "Heating": [
        "heating", "heat", "heats", "cold spots", "uneven", "magnetron", "warm",
        "burns", "defrost", "turntable", "reheat", "warming",
    ],
    "Delivery": [
        "delivery", "delivered", "shipping", "shipped", "transit", "box", "crushed",
        "dented", "scratched", "packaging", "arrived late", "delayed", "drivers",
    ],
    "Installation": [
        "installation", "install", "mounting", "brackets", "hose fittings",
        "technician", "setup", "instructions", "unlevel", "leveled",
    ],
    "Customer Support": [
        "customer support", "customer service", "support", "warranty", "ticket",
        "unresponsive", "agent", "disconnected", "resolution", "refund", "representative",
    ],
    "Durability": [
        "durability", "stopped working", "failed", "failure", "cracked", "broken",
        "longevity", "short lifespan", "months", "days", "control board", "hinges",
    ],
    "Product Quality": [
        "quality", "build quality", "flimsy", "cheap", "plastic", "defective",
        "faulty", "finish", "materials", "malfunction", "error code",
    ],
    "Performance": [
        "performance", "clean", "cleans", "cleaning", "wash", "spin", "cycle",
        "capacity", "efficient", "inefficiency", "power", "slow",
    ],
}

# Mapping from dominant aspect keywords to business-readable cluster names
CLUSTER_LABEL_MAP: dict[str, str] = {
    "Leakage": "Water Leakage, Seals & Drainage",
    "Noise": "Excessive Vibration & Mechanical Noise",
    "Cooling": "Cooling Failure & Compressor Issues",
    "Heating": "Heating Power & Temperature Inconsistency",
    "Delivery": "Delivery Delays & Transit Damage",
    "Installation": "Installation & Setup Friction",
    "Customer Support": "Customer Support & Warranty Delays",
    "Durability": "Premature Hardware & Durability Failure",
    "Product Quality": "Build Quality & Component Defects",
    "Performance": "Core Operational Performance",
}

ASPECT_PRIORITY_ORDER = [
    "Leakage",
    "Cooling",
    "Heating",
    "Noise",
    "Durability",
    "Delivery",
    "Installation",
    "Customer Support",
    "Product Quality",
    "Performance",
]


@dataclass
class NLPResult:
    """Container for processed reviews DataFrame and fitted clustering artifacts."""

    df: pd.DataFrame
    cluster_summary: pd.DataFrame
    duplicate_count: int
    missing_text_count: int
    clustering_warning: str | None = None
    cluster_representatives: dict[str, list[dict[str, Any]]] | None = None


def preprocess_text(text: Any) -> str:
    """Lowercase, strip unnecessary punctuation, and normalize whitespace."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower()
    s = re.sub(r"[^a-z0-9\s\-']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def classify_vader_sentiment(compound: float) -> str:
    """Map VADER compound score to Positive, Negative, or Neutral."""
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


def _split_clauses(text: str) -> list[str]:
    """Split review text into clauses for aspect-level sentiment estimation."""
    clauses = re.split(r"[.!?;]+|\b(?:but|however|yet|though|although)\b", text, flags=re.IGNORECASE)
    return [c.strip() for c in clauses if c.strip()]


class NLPEngine:
    """End-to-end local NLP pipeline using VADER, Aspect Extraction, TF-IDF, and K-Means."""

    def __init__(self, n_clusters: int = 8, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.analyzer = SentimentIntensityAnalyzer()

    def extract_aspects(
        self,
        raw_text: str,
        overall_sentiment: str,
        rating: int | None = None,
    ) -> tuple[list[str], dict[str, str], str]:
        """Extract all matching aspects and their per-aspect sentiment from a review."""
        clean = preprocess_text(raw_text)
        if not clean:
            return [], {}, "No Issue / Unspecified"

        clauses = _split_clauses(raw_text)
        detected: list[str] = []
        aspect_sentiments: dict[str, str] = {}

        for aspect in ASPECT_PRIORITY_ORDER:
            keywords = ASPECT_KEYWORDS[aspect]
            matched = any(
                re.search(rf"\b{re.escape(kw)}\b", clean) for kw in keywords
            )
            if not matched:
                continue

            detected.append(aspect)
            # Estimate clause-level sentiment for this aspect without diluting negative clauses
            matched_scores = []
            for clause in clauses:
                clause_clean = preprocess_text(clause)
                if any(re.search(rf"\b{re.escape(kw)}\b", clause_clean) for kw in keywords):
                    matched_scores.append(self.analyzer.polarity_scores(clause)["compound"])

            if matched_scores:
                min_clause = float(np.min(matched_scores))
                avg_clause = float(np.mean(matched_scores))
                chosen = min_clause if min_clause <= -0.05 else avg_clause
                aspect_sentiments[aspect] = classify_vader_sentiment(chosen)
            else:
                aspect_sentiments[aspect] = overall_sentiment

        # Primary issue: prefer aspects with Negative sentiment, then low-rating complaint aspects
        negative_aspects = [a for a in detected if aspect_sentiments.get(a) == "Negative"]
        if negative_aspects:
            primary_issue = negative_aspects[0]
        elif (overall_sentiment == "Negative" or (rating is not None and rating <= 2)) and detected:
            primary_issue = detected[0]
        elif overall_sentiment == "Negative" or (rating is not None and rating <= 2):
            primary_issue = "General Complaint"
        elif detected and overall_sentiment == "Neutral":
            primary_issue = detected[0]
        else:
            primary_issue = "No Issue / Positive"

        return detected, aspect_sentiments, primary_issue

    def _label_cluster(self, top_terms: list[str], cluster_df: pd.DataFrame) -> str:
        """Assign a business-readable issue label to a K-Means cluster."""
        # Score overlap between cluster top terms and aspect keyword vocabularies
        aspect_scores: dict[str, int] = {}
        joined_terms = " ".join(top_terms)
        for aspect, keywords in ASPECT_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in joined_terms)
            if score > 0:
                aspect_scores[aspect] = score

        if aspect_scores:
            best_aspect = max(aspect_scores, key=lambda a: aspect_scores[a])
            base_label = CLUSTER_LABEL_MAP.get(best_aspect, best_aspect)
        elif not cluster_df.empty and "primary_issue" in cluster_df.columns:
            mode_series = cluster_df["primary_issue"].mode()
            mode_val = mode_series.iloc[0] if not mode_series.empty else "General Complaint"
            base_label = CLUSTER_LABEL_MAP.get(mode_val, mode_val)
        else:
            base_label = "General Product Feedback"

        # Add 2 distinguishing keywords for clarity
        meaningful_terms = [t for t in top_terms if len(t) > 2][:2]
        if meaningful_terms:
            return f"{base_label} ({', '.join(meaningful_terms)})"
        return base_label

    def process_reviews(self, raw_df: pd.DataFrame) -> NLPResult:
        """Run full NLP pipeline on a reviews DataFrame."""
        if raw_df is None or raw_df.empty:
            empty_cols = [
                "review_id", "product_id", "product_name", "product_category",
                "review_date", "customer_rating", "review_text", "verified_purchase",
                "clean_text", "is_duplicate", "sentiment_compound", "sentiment_pos",
                "sentiment_neu", "sentiment_neg", "sentiment_label",
                "detected_aspects", "aspect_sentiments_json", "primary_issue",
                "is_complaint", "cluster_label",
            ]
            return NLPResult(
                df=pd.DataFrame(columns=empty_cols),
                cluster_summary=pd.DataFrame(columns=["cluster_label", "review_count", "top_keywords"]),
                duplicate_count=0,
                missing_text_count=0,
            )

        df = raw_df.copy()

        # Missing-value handling
        missing_text_mask = df["review_text"].isna() | (df["review_text"].astype(str).str.strip() == "")
        missing_text_count = int(missing_text_mask.sum())
        df["review_text"] = df["review_text"].fillna("").astype(str)
        df["product_id"] = df.get("product_id", "UNKNOWN").fillna("UNKNOWN").astype(str)
        df["product_name"] = df.get("product_name", "Unknown Product").fillna("Unknown Product").astype(str)
        df["product_category"] = df.get("product_category", "Uncategorized").fillna("Uncategorized").astype(str)
        df["customer_rating"] = pd.to_numeric(df.get("customer_rating", 3), errors="coerce").fillna(3).astype(int)
        df["verified_purchase"] = df.get("verified_purchase", True).fillna(False).astype(bool)
        df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")

        # Preprocessing & duplicate detection
        df["clean_text"] = df["review_text"].apply(preprocess_text)
        df["is_duplicate"] = df.duplicated(subset=["product_id", "clean_text"], keep="first") & (df["clean_text"] != "")
        duplicate_count = int(df["is_duplicate"].sum())

        # VADER Sentiment Analysis
        scores = df["review_text"].apply(self.analyzer.polarity_scores)
        df["sentiment_compound"] = scores.apply(lambda s: round(float(s["compound"]), 4))
        df["sentiment_pos"] = scores.apply(lambda s: round(float(s["pos"]), 4))
        df["sentiment_neu"] = scores.apply(lambda s: round(float(s["neu"]), 4))
        df["sentiment_neg"] = scores.apply(lambda s: round(float(s["neg"]), 4))
        df["sentiment_label"] = df["sentiment_compound"].apply(classify_vader_sentiment)

        # Aspect-based issue extraction
        aspects_list: list[str] = []
        aspect_json_list: list[str] = []
        primary_issues: list[str] = []

        for text, sent_lbl, rating in zip(df["review_text"], df["sentiment_label"], df["customer_rating"]):
            aspects, asp_sent, primary = self.extract_aspects(text, sent_lbl, rating=int(rating))
            aspects_list.append(" | ".join(aspects) if aspects else "None")
            aspect_json_list.append(json.dumps(asp_sent))
            primary_issues.append(primary)

        df["detected_aspects"] = aspects_list
        df["aspect_sentiments_json"] = aspect_json_list
        df["primary_issue"] = primary_issues

        # Complaint flag: Negative sentiment OR low rating (<=2) with an extracted aspect
        has_neg_aspect = df["aspect_sentiments_json"].str.contains("Negative", na=False)
        df["is_complaint"] = (
            (df["sentiment_label"] == "Negative")
            | ((df["customer_rating"] <= 2) & (df["primary_issue"] != "No Issue / Positive"))
            | has_neg_aspect
        )

        # TF-IDF + K-Means Clustering on complaint reviews
        cluster_out = self.cluster_reviews(df, n_clusters=self.n_clusters, negative_only=True)
        df = cluster_out["df"]

        return NLPResult(
            df=df,
            cluster_summary=cluster_out["cluster_summary"],
            duplicate_count=duplicate_count,
            missing_text_count=missing_text_count,
            clustering_warning=cluster_out["warning"],
            cluster_representatives=cluster_out["representatives"],
        )

    def cluster_reviews(
        self,
        processed_df: pd.DataFrame,
        n_clusters: int | None = None,
        negative_only: bool = True,
    ) -> dict[str, Any]:
        """Run TF-IDF + K-Means clustering with cosine-similarity representative selection.

        Note: TF-IDF and K-Means identify textual similarity only; human-readable
        cluster names are generated separately from top TF-IDF terms and aspect lexicons.
        """
        empty_summary = pd.DataFrame(
            columns=[
                "cluster_label", "review_count", "top_keywords", "affected_products",
                "negative_count", "neutral_count", "positive_count", "avg_similarity",
            ]
        )
        if processed_df is None or processed_df.empty:
            return {
                "df": processed_df,
                "cluster_summary": empty_summary,
                "representatives": {},
                "warning": "No reviews available for clustering.",
            }

        df = processed_df.copy()
        df["cluster_label"] = "Positive / Non-Complaint" if negative_only else "Uncategorized"
        df["cluster_similarity"] = 0.0

        if negative_only:
            mask = df["is_complaint"] & (df["clean_text"].str.len() > 0)
        else:
            mask = df["clean_text"].str.len() > 0

        target_df = df[mask]
        requested_k = n_clusters or self.n_clusters

        if len(target_df) < 6:
            return {
                "df": df,
                "cluster_summary": empty_summary,
                "representatives": {},
                "warning": (
                    f"Dataset too small for meaningful unsupervised clustering "
                    f"({len(target_df)} eligible reviews; minimum 6 required)."
                ),
            }

        k = min(requested_k, max(2, len(target_df) // 4), len(target_df))
        if len(target_df) < requested_k * 2:
            size_warning = (
                f"Small/sparse sample ({len(target_df)} reviews): automatically adjusted "
                f"clusters from {requested_k} to {k} for stability."
            )
        else:
            size_warning = None

        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        tfidf_matrix = vectorizer.fit_transform(target_df["clean_text"])
        feature_names = np.array(vectorizer.get_feature_names_out())

        if len(feature_names) < 5:
            return {
                "df": df,
                "cluster_summary": empty_summary,
                "representatives": {},
                "warning": "Text vocabulary is too sparse (< 5 unique terms) for meaningful TF-IDF clustering.",
            }

        distinct_texts = int(target_df["clean_text"].nunique())
        if distinct_texts < 2:
            return {
                "df": df,
                "cluster_summary": empty_summary,
                "representatives": {},
                "warning": "All eligible reviews have identical text; clustering requires at least 2 distinct texts.",
            }
        k = min(k, distinct_texts)

        kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        cluster_ids = kmeans.fit_predict(tfidf_matrix)
        # Cosine similarity of each review to all cluster centroids
        sim_matrix = cosine_similarity(tfidf_matrix, kmeans.cluster_centers_)
        assigned_sims = sim_matrix[np.arange(len(cluster_ids)), cluster_ids]

        order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
        id_to_label: dict[int, str] = {}
        used_labels: dict[str, int] = {}
        cluster_rows: list[dict[str, Any]] = []
        representatives: dict[str, list[dict[str, Any]]] = {}

        for cid in range(k):
            top_idx = order_centroids[cid, :6]
            top_terms = [str(feature_names[i]) for i in top_idx if i < len(feature_names)]
            cid_mask = cluster_ids == cid
            sub_df = target_df.iloc[cid_mask].copy()
            sub_sims = assigned_sims[cid_mask]
            sub_df["_sim"] = sub_sims

            label = self._label_cluster(top_terms, sub_df)
            if label in used_labels:
                used_labels[label] += 1
                label = f"{label} #{used_labels[label]}"
            else:
                used_labels[label] = 1
            id_to_label[cid] = label

            prod_counts = sub_df["product_name"].value_counts().head(3)
            affected_str = ", ".join(f"{p} ({c})" for p, c in prod_counts.items())

            neg_c = int((sub_df["sentiment_label"] == "Negative").sum())
            neu_c = int((sub_df["sentiment_label"] == "Neutral").sum())
            pos_c = int((sub_df["sentiment_label"] == "Positive").sum())

            top_reps = (
                sub_df.sort_values("_sim", ascending=False)
                .head(5)[["review_id", "product_name", "review_date", "customer_rating", "sentiment_label", "review_text", "_sim"]]
                .to_dict(orient="records")
            )
            representatives[label] = top_reps

            cluster_rows.append(
                {
                    "cluster_label": label,
                    "review_count": int(cid_mask.sum()),
                    "top_keywords": ", ".join(top_terms[:5]),
                    "affected_products": affected_str,
                    "negative_count": neg_c,
                    "neutral_count": neu_c,
                    "positive_count": pos_c,
                    "avg_similarity": round(float(np.mean(sub_sims)) if len(sub_sims) else 0.0, 3),
                }
            )

        df.loc[mask, "cluster_label"] = [id_to_label[int(c)] for c in cluster_ids]
        df.loc[mask, "cluster_similarity"] = np.round(assigned_sims, 4)

        cluster_summary = pd.DataFrame(cluster_rows).sort_values("review_count", ascending=False).reset_index(drop=True)
        return {
            "df": df,
            "cluster_summary": cluster_summary,
            "representatives": representatives,
            "warning": size_warning,
        }
