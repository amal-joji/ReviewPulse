"""Comprehensive validation tests for enhanced ReviewPulse AI features."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_data import generate_synthetic_reviews
from insights_engine import generate_cluster_insights, generate_product_insights
from issue_detector import detect_issues
from nlp_engine import NLPEngine
from utils import (
    apply_column_mapping_and_clean,
    get_sample_csv_template,
    run_full_pipeline,
    suggest_column_mapping,
)


def test_flexible_column_mapping_and_cleaning() -> None:
    """Test uploading CSV with alternative column names, duplicates, and missing values."""
    alt_df = pd.DataFrame(
        [
            {"comment": "Water leaking from bottom of washer.", "product": "Washer X", "date": "2026-12-01", "stars": "1 star"},
            {"comment": "Water leaking from bottom of washer.", "product": "Washer X", "date": "2026-12-01", "stars": "1 star"},
            {"comment": "", "product": "Washer X", "date": "2026-12-02", "stars": "2"},
            {"comment": "Great fridge, cools fast.", "product": "Fridge Y", "date": "invalid-date", "stars": "5"},
            {"comment": "Compressor noise is very loud.", "product": "Fridge Y", "date": "2026-12-05", "stars": "2"},
        ]
    )
    mapping = suggest_column_mapping(alt_df.columns.tolist())
    assert mapping["review_text"] == "comment"
    assert mapping["product_name"] == "product"
    assert mapping["review_date"] == "date"
    assert mapping["customer_rating"] == "stars"

    ok, errs, cleaned, stats = apply_column_mapping_and_clean(alt_df, mapping, remove_duplicates=True)
    assert ok is True
    assert not errs
    assert stats["duplicates_removed"] == 1
    assert stats["missing_text_dropped"] == 1
    assert stats["invalid_dates_dropped"] == 1
    assert len(cleaned) == 2

    # Invalid CSV (missing mandatory review_text mapping)
    bad_df = pd.DataFrame({"foo": [1, 2], "bar": ["a", "b"]})
    bad_map = suggest_column_mapping(bad_df.columns.tolist())
    ok_bad, errs_bad, _, _ = apply_column_mapping_and_clean(bad_df, bad_map)
    assert ok_bad is False
    assert len(errs_bad) >= 1


def test_similar_complaints_clustered_together() -> None:
    """Verify semantically similar leakage complaints group into the same cluster."""
    df = pd.DataFrame(
        [
            {"review_id": "R1", "product_id": "P1", "product_name": "WM-1", "product_category": "Washing Machines", "review_date": "2026-12-01", "customer_rating": 1, "review_text": "The washing machine leaks water during every cycle.", "verified_purchase": True},
            {"review_id": "R2", "product_id": "P1", "product_name": "WM-1", "product_category": "Washing Machines", "review_date": "2026-12-02", "customer_rating": 1, "review_text": "Water is coming out from the bottom of the washer.", "verified_purchase": True},
            {"review_id": "R3", "product_id": "P1", "product_name": "WM-1", "product_category": "Washing Machines", "review_date": "2026-12-03", "customer_rating": 1, "review_text": "There is leakage near the washing machine door.", "verified_purchase": True},
            {"review_id": "R4", "product_id": "P2", "product_name": "RF-1", "product_category": "Refrigerators", "review_date": "2026-12-01", "customer_rating": 1, "review_text": "Loud compressor noise and buzzing sound all night.", "verified_purchase": True},
            {"review_id": "R5", "product_id": "P2", "product_name": "RF-1", "product_category": "Refrigerators", "review_date": "2026-12-02", "customer_rating": 1, "review_text": "Compressor humming noise is unbearable in kitchen.", "verified_purchase": True},
            {"review_id": "R6", "product_id": "P2", "product_name": "RF-1", "product_category": "Refrigerators", "review_date": "2026-12-03", "customer_rating": 1, "review_text": "Terrible loud rattling compressor noise.", "verified_purchase": True},
        ]
    )
    nlp = NLPEngine(n_clusters=2)
    res = nlp.process_reviews(df)
    assert len(res.cluster_summary) == 2
    leak_labels = set(res.df.loc[res.df["review_id"].isin(["R1", "R2", "R3"]), "cluster_label"])
    noise_labels = set(res.df.loc[res.df["review_id"].isin(["R4", "R5", "R6"]), "cluster_label"])
    assert len(leak_labels) == 1
    assert len(noise_labels) == 1
    assert leak_labels != noise_labels


def test_small_dataset_clustering_warning() -> None:
    """Small datasets (< 6 complaints) should emit a clear warning instead of misleading clusters."""
    tiny = pd.DataFrame(
        [
            {"review_id": "R1", "product_id": "P1", "product_name": "WM", "product_category": "Washing Machines", "review_date": "2026-12-01", "customer_rating": 1, "review_text": "Broken latch.", "verified_purchase": True},
            {"review_id": "R2", "product_id": "P1", "product_name": "WM", "product_category": "Washing Machines", "review_date": "2026-12-02", "customer_rating": 1, "review_text": "Leaking water.", "verified_purchase": True},
        ]
    )
    res = NLPEngine().process_reviews(tiny)
    assert res.clustering_warning is not None
    assert "too small" in res.clustering_warning.lower()


def test_full_pipeline_replacement_and_insights() -> None:
    """Verify uploaded data replaces demo metrics, generates AI insights, and exports cleanly."""
    template_csv = get_sample_csv_template()
    assert b"review_text" in template_csv

    raw_demo = generate_synthetic_reviews(num_reviews=5500, seed=42)
    demo_state = run_full_pipeline(raw_demo)
    assert demo_state["issues_df"]["rolling_z_score"].max() > 2.0
    assert not demo_state["daily_trend"].empty
    assert not demo_state["weekly_trend"].empty

    prod_insights = generate_product_insights(
        demo_state["processed_df"], demo_state["issues_df"], risk_df=demo_state["risk_df"]
    )
    assert len(prod_insights) > 0
    assert "customer_impact" in prod_insights[0]
    assert "prioritization_explanation" in prod_insights[0]

    cl_insights = generate_cluster_insights(
        demo_state["processed_df"], demo_state["cluster_summary"], demo_state["cluster_representatives"]
    )
    assert len(cl_insights) > 0
    assert not cl_insights[0]["supporting_reviews"].empty

    # Replace with custom small dataset
    custom_df = pd.DataFrame(
        [
            {"review_id": f"C-{i}", "product_id": "CUST-1", "product_name": "CustomOven", "product_category": "Microwave Ovens", "review_date": f"2026-12-0{(i%6)+1}", "customer_rating": 1, "review_text": "Uneven heating and cold spots every time.", "verified_purchase": True}
            for i in range(8)
        ]
    )
    new_state = run_full_pipeline(custom_df)
    assert len(new_state["processed_df"]) == 8
    assert set(new_state["processed_df"]["product_name"]) == {"CustomOven"}
