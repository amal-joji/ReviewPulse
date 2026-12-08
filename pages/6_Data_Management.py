"""Page 6: Advanced CSV Upload, Column Mapping, Cleaning & Exports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import (
    DEFAULT_DATA_PATH,
    MANDATORY_UPLOAD_FIELDS,
    REQUIRED_COLUMNS,
    apply_column_mapping_and_clean,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    get_sample_csv_template,
    render_sidebar_brand,
    run_full_pipeline,
    suggest_column_mapping,
)

st.set_page_config(page_title="Data Management | ReviewPulse AI", page_icon="🗂️", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

st.title("🗂️ Data Management & CSV Ingestion")
st.caption("Upload real customer review CSVs with flexible column mapping, automated cleaning, and full pipeline execution.")

st.markdown("### 1. Download Sample CSV Template")
st.download_button(
    "📄 Download Sample CSV Template",
    data=get_sample_csv_template(),
    file_name="reviewpulse_sample_template.csv",
    mime="text/csv",
)

st.markdown("---")
st.markdown("### 2. Upload & Map Customer Reviews CSV")
st.markdown(
    f"**Mandatory fields:** `{', '.join(MANDATORY_UPLOAD_FIELDS)}` &nbsp;|&nbsp; "
    f"**Optional (auto-generated if absent):** `review_id, product_id, product_category, customer_rating, verified_purchase`"
)

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
if uploaded is not None:
    try:
        raw_upload = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse CSV file: {exc}")
        raw_upload = None

    if raw_upload is not None:
        if raw_upload.empty:
            st.error("Uploaded CSV file contains 0 rows.")
        else:
            st.markdown(f"**Detected Columns ({len(raw_upload.columns)}):** `{'`, `'.join(raw_upload.columns.astype(str))}`")
            with st.expander("Preview Raw Uploaded CSV (first 10 rows)", expanded=True):
                st.dataframe(raw_upload.head(10), use_container_width=True, hide_index=True)

            st.markdown("#### Column Mapping")
            suggested = suggest_column_mapping(raw_upload.columns.tolist())
            col_choices = ["(Not Mapped / Auto-generate)"] + raw_upload.columns.tolist()

            user_mapping: dict[str, str | None] = {}
            map_cols = st.columns(4)
            for idx, target_col in enumerate(REQUIRED_COLUMNS):
                with map_cols[idx % 4]:
                    default_src = suggested.get(target_col)
                    default_idx = col_choices.index(default_src) if default_src in col_choices else 0
                    label = f"{target_col} *" if target_col in MANDATORY_UPLOAD_FIELDS else target_col
                    chosen = st.selectbox(label, col_choices, index=default_idx, key=f"map_{target_col}")
                    user_mapping[target_col] = None if chosen == "(Not Mapped / Auto-generate)" else chosen

            remove_dups = st.checkbox("Remove duplicate reviews (by product + normalized text)", value=True)

            ok, errs, cleaned_df, clean_stats = apply_column_mapping_and_clean(
                raw_upload, user_mapping, remove_duplicates=remove_dups
            )
            if not ok:
                for e in errs:
                    st.error(e)
            else:
                st.success(
                    f"Validation & Cleaning Passed: {clean_stats['final_rows']:,} clean rows ready "
                    f"(dropped {clean_stats['missing_text_dropped']} empty reviews, "
                    f"{clean_stats['invalid_dates_dropped']} invalid dates, "
                    f"{clean_stats['duplicates_removed']} duplicates)."
                )
                c_dl, c_proc = st.columns(2)
                with c_dl:
                    st.download_button(
                        "⬇️ Download Cleaned Data (CSV)",
                        data=cleaned_df.to_csv(index=False).encode("utf-8"),
                        file_name="reviewpulse_cleaned_input.csv",
                        mime="text/csv",
                    )
                with c_proc:
                    if st.button("🚀 Process Uploaded Reviews & Update Dashboard", type="primary"):
                        with st.spinner("Running VADER sentiment, aspect extraction, TF-IDF clustering, and alert engine..."):
                            new_state = run_full_pipeline(
                                cleaned_df,
                                issue_cfg=state["issue_cfg"],
                                alert_cfg=state["alert_cfg"],
                                risk_weights=state["risk_weights"],
                            )
                            st.session_state["pipeline_state"] = new_state
                            st.session_state["is_synthetic_demo"] = False
                            st.session_state["data_source_label"] = f"Uploaded: {uploaded.name} ({len(cleaned_df):,} rows)"
                            st.success("Uploaded dataset processed! All dashboard pages now reflect your data.")
                            st.rerun()

st.markdown("---")
st.markdown("### 3. Restore Demonstration Dataset")
if st.button("Restore Synthetic Demonstration Dataset"):
    demo_df = pd.read_csv(DEFAULT_DATA_PATH)
    with st.spinner("Restoring synthetic demonstration dataset..."):
        st.session_state["pipeline_state"] = run_full_pipeline(
            demo_df,
            issue_cfg=state["issue_cfg"],
            alert_cfg=state["alert_cfg"],
            risk_weights=state["risk_weights"],
        )
        st.session_state["is_synthetic_demo"] = True
        st.session_state["data_source_label"] = f"Synthetic Demo ({len(demo_df):,} reviews)"
        st.success("Demonstration dataset restored.")
        st.rerun()

st.markdown("---")
st.markdown("### 4. Active Dataset Quality & Export Center")
q1, q2, q3 = st.columns(3)
q1.metric("Processed Reviews", f"{len(state['processed_df']):,}")
q2.metric("Detected Duplicates", f"{state['duplicate_count']:,}")
q3.metric("Missing Review Texts Handled", f"{state['missing_text_count']:,}")

d1, d2, d3 = st.columns(3)
with d1:
    st.download_button(
        "⬇️ Download Processed Reviews (CSV)",
        data=state["processed_df"].to_csv(index=False).encode("utf-8"),
        file_name="reviewpulse_processed_reviews.csv",
        mime="text/csv",
    )
with d2:
    st.download_button(
        "⬇️ Download Detected Issues (CSV)",
        data=state["issues_df"].to_csv(index=False).encode("utf-8"),
        file_name="reviewpulse_detected_issues.csv",
        mime="text/csv",
    )
with d3:
    st.download_button(
        "⬇️ Download Early Warning Alerts (CSV)",
        data=state["alerts_df"].to_csv(index=False).encode("utf-8"),
        file_name="reviewpulse_alerts.csv",
        mime="text/csv",
    )
