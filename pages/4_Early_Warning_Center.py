"""Page 4: Early Warning Center."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from alert_engine import AlertConfig
from issue_detector import IssueDetectionConfig
from risk_engine import RiskWeights
from utils import (
    RISK_COLORS,
    apply_enterprise_theme,
    ensure_pipeline_loaded,
    get_risk_methodology_note,
    recompute_from_thresholds,
    render_kpi_card,
    render_sidebar_brand,
    risk_badge_html,
    style_plotly_fig,
)

st.set_page_config(page_title="Early Warning Center | ReviewPulse AI", page_icon="🚨", layout="wide")
apply_enterprise_theme()
state = ensure_pipeline_loaded()
render_sidebar_brand()

st.title("🚨 Early Warning Center")
st.caption(
    f"Automated anomaly detection for complaint surges and high-risk products. "
    f"({state.get('anomaly_method_note', 'Rolling Z-score active')})"
)

with st.expander("⚙️ Configure Detection Thresholds & Risk Weights", expanded=False):
    cur_i: IssueDetectionConfig = state["issue_cfg"]
    cur_a: AlertConfig = state["alert_cfg"]
    cur_w: RiskWeights = state["risk_weights"]

    t1, t2, t3, t4, t5 = st.columns(5)
    with t1:
        min_em_vol = st.number_input("Min Current-Week (Emerging)", min_value=1, max_value=50, value=int(cur_i.min_emerging_volume))
    with t2:
        pct_thresh = st.number_input("WoW % Threshold", min_value=10.0, max_value=500.0, value=float(cur_i.pct_increase_threshold), step=10.0)
    with t3:
        z_thresh = st.number_input("Rolling Z-Score Threshold", min_value=0.5, max_value=5.0, value=float(cur_i.z_score_threshold), step=0.25)
    with t4:
        vol_alert = st.number_input("Alert Volume Threshold", min_value=1, max_value=100, value=int(cur_a.volume_alert_threshold))
    with t5:
        min_rec_vol = st.number_input("Min Recurring Volume", min_value=1, max_value=50, value=int(cur_i.min_recurring_volume))

    st.markdown("**Risk Score Factor Weights (auto-normalized to 100%)**")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        wf = st.slider("Complaint Frequency", 0.0, 1.0, float(cur_w.complaint_frequency), 0.05)
    with w2:
        wn = st.slider("Negative Sentiment", 0.0, 1.0, float(cur_w.negative_sentiment), 0.05)
    with w3:
        ws = st.slider("Issue Severity", 0.0, 1.0, float(cur_w.issue_severity), 0.05)
    with w4:
        wg = st.slider("Recent Growth", 0.0, 1.0, float(cur_w.recent_growth), 0.05)

    if st.button("Apply Thresholds & Recalculate", type="primary"):
        new_i = IssueDetectionConfig(
            min_recurring_volume=int(min_rec_vol),
            min_emerging_volume=int(min_em_vol),
            pct_increase_threshold=float(pct_thresh),
            z_score_threshold=float(z_thresh),
        )
        new_a = AlertConfig(
            volume_alert_threshold=int(vol_alert),
            min_emerging_volume=int(min_em_vol),
            pct_increase_threshold=float(pct_thresh),
        )
        new_w = RiskWeights(complaint_frequency=wf, negative_sentiment=wn, issue_severity=ws, recent_growth=wg)
        state = recompute_from_thresholds(new_i, new_a, new_w)
        st.success("Thresholds updated and alerts recalculated.")

alerts_df = state["alerts_df"]
issues_df = state["issues_df"]
risk_df = state["risk_df"]
weekly_trend = state.get("weekly_trend")

crit_cnt = int((alerts_df["priority"] == "Critical").sum()) if not alerts_df.empty else 0
high_cnt = int((alerts_df["priority"] == "High").sum()) if not alerts_df.empty else 0
med_cnt = int((alerts_df["priority"] == "Medium").sum()) if not alerts_df.empty else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Critical Alerts", f"{crit_cnt}", "Immediate investigation", accent="#EF4444")
with k2:
    render_kpi_card("High Priority Alerts", f"{high_cnt}", "Elevated surge/severity", accent="#F97316")
with k3:
    render_kpi_card("Medium Alerts", f"{med_cnt}", "Watchlist monitoring", accent="#F59E0B")
with k4:
    render_kpi_card("Emerging Issues", f"{state['total_emerging_issues']}", "Passing min-volume guard", accent="#38BDF8")

pri_options = ["Critical", "High", "Medium", "Low"]
sel_pri = st.multiselect("Filter Alerts by Priority", pri_options, default=pri_options)

if alerts_df.empty:
    st.success("No alerts triggered under the current thresholds.")
else:
    filtered_alerts = alerts_df[alerts_df["priority"].isin(sel_pri)]
    st.markdown("### Active Early-Warning Alerts")
    for _, al in filtered_alerts.iterrows():
        color = RISK_COLORS.get(al["priority"], "#38BDF8")
        st.markdown(
            f"""
            <div class="rp-alert-card" style="border-left: 5px solid {color};">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-size:1.08rem; font-weight:700; color:#F8FAFC;">
                        [{al['alert_id']}] {al['product_name']} &mdash; {al['issue_category']}
                    </span>
                    <span>
                        Priority: {risk_badge_html(al['priority'])} &nbsp;
                        Severity: {risk_badge_html(al['severity'])}
                    </span>
                </div>
                <div style="color:#E2E8F0; font-size:0.92rem; margin-bottom:8px;">
                    <strong>Previous Week:</strong> {al['previous_week_count']} complaints &nbsp;|&nbsp;
                    <strong>Current Week:</strong> {al['current_week_count']} complaints &nbsp;|&nbsp;
                    <strong>Change:</strong> {al['pct_change_display']} &nbsp;|&nbsp;
                    <strong>Baseline Avg:</strong> {al['baseline_weekly_avg']}/wk
                </div>
                <div style="color:#BAE6FD; font-size:0.88rem; margin-bottom:6px;">
                    {al['evidence_summary']}
                </div>
                <div style="color:#94A3B8; font-size:0.86rem;">
                    <strong>{al['recommended_investigation']}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

emerging_df = issues_df[issues_df["is_emerging"]].copy() if not issues_df.empty else issues_df
c1, c2 = st.columns(2)
with c1:
    st.markdown("### Week-over-Week Complaint Increases")
    if emerging_df.empty:
        st.info("No emerging issues currently exceed thresholds.")
    else:
        emerging_df["label"] = emerging_df["product_name"] + " — " + emerging_df["issue_category"]
        melted = emerging_df.melt(
            id_vars=["label", "priority"],
            value_vars=["previous_week_count", "current_week_count"],
            var_name="Window",
            value_name="Complaints",
        )
        melted["Window"] = melted["Window"].replace(
            {"previous_week_count": "Previous Week", "current_week_count": "Current Week"}
        )
        fig_wow = px.bar(
            melted,
            x="label",
            y="Complaints",
            color="Window",
            barmode="group",
            color_discrete_map={"Previous Week": "#64748B", "Current Week": "#EF4444"},
        )
        st.plotly_chart(style_plotly_fig(fig_wow, "Previous Week vs. Current Week (Emerging)"), use_container_width=True)

with c2:
    st.markdown("### Emerging Issue Trend Over Time")
    if emerging_df.empty or weekly_trend is None or weekly_trend.empty:
        st.info("Insufficient emerging trend history.")
    else:
        em_pairs = set(zip(emerging_df["product_name"], emerging_df["issue_category"]))
        em_trend = weekly_trend[
            weekly_trend.apply(lambda r: (r["product_name"], r["issue_category"]) in em_pairs, axis=1)
        ].copy()
        if not em_trend.empty:
            em_trend["Series"] = em_trend["product_name"] + " — " + em_trend["issue_category"]
            fig_emt = px.line(em_trend, x="period", y="complaints", color="Series", markers=True)
            st.plotly_chart(style_plotly_fig(fig_emt, "Weekly Trajectory of Emerging Issues"), use_container_width=True)

st.markdown("### Product Risk Classification Overview")
if not risk_df.empty:
    st.dataframe(
        risk_df[
            [
                "product_name", "product_category", "risk_score", "risk_level",
                "health_score", "complaint_count", "negative_pct",
                "current_week_complaints", "top_risk_driver",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
st.caption(get_risk_methodology_note())
