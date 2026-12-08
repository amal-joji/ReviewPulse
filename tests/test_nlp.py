"""Automated tests for ReviewPulse AI NLP Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlp_engine import NLPEngine, classify_vader_sentiment, preprocess_text


def test_preprocess_and_sentiment() -> None:
    assert preprocess_text("  Hello!!   WORLD?? ") == "hello world"
    assert preprocess_text(None) == ""
    assert classify_vader_sentiment(0.5) == "Positive"
    assert classify_vader_sentiment(-0.4) == "Negative"
    assert classify_vader_sentiment(0.0) == "Neutral"


def test_multi_aspect_and_duplicate_detection() -> None:
    engine = NLPEngine(n_clusters=2)
    df = pd.DataFrame(
        [
            {
                "review_id": "R1",
                "product_id": "P1",
                "product_name": "WM-500",
                "product_category": "Washing Machines",
                "review_date": "2026-12-01",
                "customer_rating": 1,
                "review_text": "Great cleaning performance, but serious water leakage and loud vibration noise!",
                "verified_purchase": True,
            },
            {
                "review_id": "R2",
                "product_id": "P1",
                "product_name": "WM-500",
                "product_category": "Washing Machines",
                "review_date": "2026-12-02",
                "customer_rating": 1,
                "review_text": "Great cleaning performance, but serious water leakage and loud vibration noise!",
                "verified_purchase": True,
            },
            {
                "review_id": "R3",
                "product_id": "P1",
                "product_name": "WM-500",
                "product_category": "Washing Machines",
                "review_date": "2026-12-03",
                "customer_rating": 5,
                "review_text": None,
                "verified_purchase": False,
            },
        ]
    )
    res = engine.process_reviews(df)
    assert res.duplicate_count == 1
    assert res.missing_text_count == 1
    aspects = res.df.loc[0, "detected_aspects"]
    assert "Leakage" in aspects
    assert "Noise" in aspects
    assert not res.df.loc[0, "cluster_label"].startswith("Cluster ")


def test_empty_dataframe_handling() -> None:
    engine = NLPEngine()
    res = engine.process_reviews(pd.DataFrame())
    assert res.df.empty
    assert res.duplicate_count == 0
