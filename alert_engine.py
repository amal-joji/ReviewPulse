"""Automated Early Warning and Alert Engine for ReviewPulse AI.

Generates actionable, prioritized alerts by evaluating:
1. Complaint volume exceeding configured thresholds
2. Significant week-over-week complaint spikes
3. High/Critical severity recurring issues
4. Previously uncommon issues surging in frequency

Clearly separates automatically detected statistical evidence from suggested
engineering/operations investigation steps (never claiming a confirmed physical defect).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

RECOMMENDED_INVESTIGATIONS: dict[str, dict[str, str]] = {
    "Leakage": {
        "Washing Machines": "Suggested investigation: Inspect inlet valves, door boot gaskets, drain hose clamps, and recent manufacturing batch tolerances.",
        "Dishwashers": "Suggested investigation: Review drain pump assembly, sump filter clogging patterns, and door lower seal integrity.",
        "_default": "Suggested investigation: Inspect fluid seals, hose connections, and drainage pathways on affected units.",
    },
    "Noise": {
        "Washing Machines": "Suggested investigation: Audit drum suspension springs, shock absorbers, shipping bolt removal guidance, and spin balance calibration.",
        "Refrigerators": "Suggested investigation: Inspect compressor mounting grommets, fan blade clearances, and tubing vibration isolation.",
        "_default": "Suggested investigation: Check rotating assembly balance, motor mounts, and acoustic dampening components.",
    },
    "Cooling": {
        "Refrigerators": "Suggested investigation: Audit compressor relay/inverter reliability, evaporator frost sensors, and refrigerant charge QC.",
        "Air Conditioners": "Suggested investigation: Inspect refrigerant line seals, airflow blower calibration, and thermostat sensor placement.",
        "_default": "Suggested investigation: Evaluate thermal exchange efficiency, compressor cycling, and temperature sensor accuracy.",
    },
    "Heating": {
        "Microwave Ovens": "Suggested investigation: Inspect magnetron output consistency, waveguide cover, and turntable motor rotation.",
        "_default": "Suggested investigation: Audit heating element tolerances and thermal cutoff calibration.",
    },
    "Delivery": {
        "_default": "Suggested investigation: Review carrier handling damage logs, corner-crush packaging foam spec, and last-mile delivery SLA compliance.",
    },
    "Installation": {
        "_default": "Suggested investigation: Audit included mounting/hose kit BOM completeness, quick-start guide clarity, and third-party installer scheduling.",
    },
    "Customer Support": {
        "_default": "Suggested investigation: Review warranty ticket queue times, first-contact resolution scripts, and spare-parts dispatch bottlenecks.",
    },
    "Durability": {
        "_default": "Suggested investigation: Analyze early-life component failure rates (control boards, hinges, latches) by supplier lot and serial range.",
    },
    "Product Quality": {
        "_default": "Suggested investigation: Conduct incoming QC audit on plastic/trim sub-assemblies and end-of-line functional test pass rates.",
    },
    "Performance": {
        "_default": "Suggested investigation: Benchmark cycle efficiency against spec and review firmware/control-logic parameters.",
    },
}


@dataclass
class AlertConfig:
    """Configurable thresholds for alert generation."""

    volume_alert_threshold: int = 10
    min_emerging_volume: int = 5
    pct_increase_threshold: float = 50.0


def _get_recommendation(issue_category: str, product_category: str) -> str:
    cat_map = RECOMMENDED_INVESTIGATIONS.get(issue_category, {})
    return cat_map.get(
        product_category,
        cat_map.get(
            "_default",
            "Suggested investigation: Review recent customer feedback samples and correlate with recent production/logistics batches.",
        ),
    )


def generate_alerts(
    issues_df: pd.DataFrame,
    config: Optional[AlertConfig] = None,
) -> pd.DataFrame:
    """Generate prioritized early-warning alerts from detected issues."""
    cols = [
        "alert_id", "product_id", "product_name", "product_category",
        "issue_category", "total_complaints", "previous_week_count",
        "current_week_count", "baseline_weekly_avg", "pct_change",
        "pct_change_display", "severity", "priority", "trigger_reasons",
        "evidence_summary", "recommended_investigation",
    ]
    if issues_df is None or issues_df.empty:
        return pd.DataFrame(columns=cols)

    cfg = config or AlertConfig()
    alerts: list[dict] = []
    idx = 1

    for _, row in issues_df.iterrows():
        cur_cnt = int(row["current_week_count"])
        prev_cnt = int(row["previous_week_count"])
        total_cnt = int(row["total_complaints"])
        base_avg = float(row["baseline_weekly_avg"])
        is_emerging = bool(row["is_emerging"])
        severity = str(row["severity"])
        priority = str(row["priority"])

        reasons: list[str] = []
        if cur_cnt >= cfg.volume_alert_threshold:
            reasons.append(f"Current-week volume ({cur_cnt}) >= threshold ({cfg.volume_alert_threshold})")
        if is_emerging:
            reasons.append(f"Emerging surge detected ({row['wow_display']} WoW)")
        if severity in ("High", "Critical") and total_cnt >= 10:
            reasons.append(f"{severity}-severity recurring pattern ({total_cnt} total complaints)")
        if base_avg < 2.5 and cur_cnt >= max(6, cfg.min_emerging_volume):
            reasons.append(f"Previously uncommon issue ({base_avg:.1f}/wk baseline -> {cur_cnt} this week)")

        if not reasons:
            continue

        evidence = (
            f"Detected Evidence: {row['product_name']} recorded {cur_cnt} complaints for "
            f"'{row['issue_category']}' in the current week vs. {prev_cnt} in the previous week "
            f"({row['wow_display']}; historical baseline {base_avg:.1f}/week; "
            f"avg rating {row['avg_rating']:.1f}/5.0, {row['negative_share']*100:.0f}% negative sentiment)."
        )
        rec = _get_recommendation(str(row["issue_category"]), str(row["product_category"]))

        alerts.append(
            {
                "alert_id": f"ALT-{idx:03d}",
                "product_id": row["product_id"],
                "product_name": row["product_name"],
                "product_category": row["product_category"],
                "issue_category": row["issue_category"],
                "total_complaints": total_cnt,
                "previous_week_count": prev_cnt,
                "current_week_count": cur_cnt,
                "baseline_weekly_avg": base_avg,
                "pct_change": row["wow_pct_change"],
                "pct_change_display": row["wow_display"],
                "severity": severity,
                "priority": priority,
                "trigger_reasons": " | ".join(reasons),
                "evidence_summary": evidence,
                "recommended_investigation": rec,
            }
        )
        idx += 1

    if not alerts:
        return pd.DataFrame(columns=cols)

    priority_rank = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}
    alerts_df = pd.DataFrame(alerts)
    alerts_df["_p_rank"] = alerts_df["priority"].map(priority_rank).fillna(0)
    alerts_df = (
        alerts_df.sort_values(["_p_rank", "current_week_count", "total_complaints"], ascending=[False, False, False])
        .drop(columns=["_p_rank"])
        .reset_index(drop=True)
    )
    alerts_df["alert_id"] = [f"ALT-{i:03d}" for i in range(1, len(alerts_df) + 1)]
    return alerts_df
