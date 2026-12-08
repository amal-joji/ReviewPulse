"""Synthetic dataset generator for ReviewPulse AI.

Generates a reproducible dataset of 5,500+ appliance customer reviews across
five product categories with deliberate recurring issues and recent-week
emerging spikes for demonstrating early warning detection.

Note: All generated data is synthetic demonstration data, not real customer feedback.
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_NUM_REVIEWS = 5500
DEFAULT_END_DATE = date(2026, 12, 6)

PRODUCTS = [
    ("PROD-WM500", "WM-500 ProWash", "Washing Machines"),
    ("PROD-WM300", "WM-300 EcoSpin", "Washing Machines"),
    ("PROD-RF900", "RF-900 FrostGuard", "Refrigerators"),
    ("PROD-RF600", "RF-600 CoolMax", "Refrigerators"),
    ("PROD-DW400", "DW-400 AquaJet", "Dishwashers"),
    ("PROD-DW200", "DW-200 QuietClean", "Dishwashers"),
    ("PROD-AC750", "AC-750 ArcticBreeze", "Air Conditioners"),
    ("PROD-AC500", "AC-500 SmartCool", "Air Conditioners"),
    ("PROD-MW250", "MW-250 QuickHeat", "Microwave Ovens"),
    ("PROD-MW180", "MW-180 ChefWave", "Microwave Ovens"),
]

POSITIVE_TEMPLATES = {
    "Washing Machines": [
        "Very happy with the {product}. Clothes come out spotless and the spin cycle is super quiet.",
        "Excellent washing machine! Energy efficient, easy to use controls, and gentle on delicates.",
        "We upgraded to the {product} last month and it handles heavy blankets effortlessly. Great build quality.",
        "Fast delivery and smooth installation. The {product} cleans much better than our old unit.",
        "Love the steam sanitize feature on the {product}. Quiet operation even at 1200 RPM.",
    ],
    "Refrigerators": [
        "The {product} keeps produce fresh for weeks. Spacious shelves and sleek stainless finish.",
        "Whisper-quiet compressor and rock-solid temperature stability. Very pleased with the {product}.",
        "Great cooling performance and well-organized freezer drawers. Worth every penny.",
        "Delivered on time and set up cleanly. The {product} cooled down to target temperature within two hours.",
        "Love the ice maker and dual-zone cooling on the {product}. Looks fantastic in our kitchen.",
    ],
    "Dishwashers": [
        "The {product} leaves glasses sparkling without pre-rinsing. Barely audible during cycles.",
        "Solid build quality and flexible third rack. Best dishwasher we have owned.",
        "Quick wash cycle works wonders for daily dishes. Dry performance is impressive on the {product}.",
        "Easy installation and zero leaks. The {product} handles baked-on pots really well.",
        "Quiet, efficient, and reliable. The {product} exceeded our expectations.",
    ],
    "Air Conditioners": [
        "The {product} cools our living room in under 15 minutes even on 95-degree afternoons.",
        "Super quiet inverter mode and noticeable drop in our electricity bill. Highly recommend {product}.",
        "Smart thermostat control works seamlessly. Great airflow and consistent cooling.",
        "Compact, sleek, and powerful. The {product} runs quietly all night without disturbing sleep.",
        "Installation was straightforward and cooling performance is top-notch.",
    ],
    "Microwave Ovens": [
        "The {product} heats leftovers evenly without drying them out. Sensor reheat is spot-on.",
        "Sleek design, intuitive keypad, and powerful 1100W heating. Very satisfied.",
        "Quiet turntable and fast defrosting. The {product} is a great addition to our counter.",
        "Sturdy door latch and bright interior LED. Works reliably every single day.",
        "Heats soup and beverages quickly and evenly. Great value for the price.",
    ],
}

NEUTRAL_TEMPLATES = [
    "The {product} does the job as expected. Nothing extraordinary, but no major complaints either.",
    "Average performance from the {product}. Controls take a little getting used to, otherwise fine.",
    "Decent appliance for the price point. Packaging was a bit scuffed on arrival, unit works okay.",
    "Works fine so far after three weeks. Slightly noisier than advertised, yet acceptable.",
    "Standard features and fair build quality on the {product}. Meets basic household needs.",
    "Delivery took a day longer than scheduled, though the {product} itself operates normally.",
]

MIXED_TEMPLATES = [
    "The {product} has great overall performance, but the delivery crew dented the side panel and customer support took days to reply.",
    "Cleaning quality is impressive on the {product}, however it makes a noticeable rattling noise during operation.",
    "Love the design and features, yet installation was frustrating due to missing mounting brackets.",
    "Cools well when running, but the build quality of the plastic trays feels flimsy and cheap.",
    "Good daily performance, though customer service was unhelpful when I asked about the warranty registration.",
]

GENERAL_COMPLAINT_TEMPLATES = {
    "Delivery": [
        "Terrible delivery experience for the {product}. Arrived four days late with a crushed box and scratched front panel.",
        "Delivery drivers left the {product} in the driveway in the rain without calling. Packaging was soaked.",
        "Shipping was delayed twice and the outer casing arrived dented during transit.",
    ],
    "Installation": [
        "Installation was a nightmare. The {product} came with wrong-sized hose fittings and confusing instructions.",
        "Technician missed two installation appointments for our {product}. Poor setup coordination.",
        "Mounting kit was incomplete out of the box, forcing us to buy extra parts for installation.",
    ],
    "Customer Support": [
        "Called customer support three times about a warranty claim on the {product} and got disconnected twice.",
        "Customer service is completely unresponsive. Submitted a support ticket two weeks ago with no resolution.",
        "Support agent refused to schedule a technician visit despite obvious hardware malfunction.",
    ],
    "Durability": [
        "The {product} stopped working completely after just four months of light household use. Terrible durability.",
        "Control board failed within 60 days. Expected much better longevity at this price.",
        "Plastic hinges and handle cracked within weeks. Very poor durability and cheap materials.",
    ],
}

INJECTED_ISSUE_TEMPLATES = {
    "WM_LEAKAGE": [
        "Serious water leakage from underneath the {product} mid-cycle. Flooded our laundry room floor!",
        "The {product} is leaking water around the front door seal and inlet valve every time it fills.",
        "Noticeable puddle of water under the {product} after every wash. Gasket or inlet hose seems defective.",
        "Water leaks steadily from the bottom left corner during rinse cycle. Huge mess and safety hazard.",
        "After 10 washes, the {product} started leaking water badly from the drum seal. Had to shut off the valve.",
    ],
    "WM_VIBRATION": [
        "Excessive vibration on the {product} during spin cycle—the whole machine walks across the floor and bangs loudly!",
        "The {product} shakes violently and makes a deafening thumping noise whenever spinning heavy loads.",
        "Unacceptable vibration and loud knocking sound even on a leveled floor with small loads.",
    ],
    "RF_COOLING": [
        "Complete cooling failure on the {product}. Fridge compartment stays at 55F and ice cream melted in the freezer.",
        "The {product} stopped cooling properly after two weeks. Food spoiled because the temperature keeps rising.",
        "Cooling performance is terrible—freezer frosts over while the fresh food section is warm.",
    ],
    "RF_NOISE": [
        "Loud compressor noise coming from the {product} all night. Sounds like a buzzing motor and rattling pipes.",
        "The {product} compressor makes an unbearable high-pitched hum and metallic clunk every hour.",
        "Constant loud humming and vibration from the back compressor panel. Way too noisy for an open kitchen.",
    ],
    "DW_DRAINAGE": [
        "Water drainage problem on the {product}: standing dirty water remains at the bottom after every cycle.",
        "The {product} refuses to drain and flashes a drain pump error code halfway through washing.",
        "Clogged drainage and water pooling inside the tub, causing a terrible smell. Pump seems faulty.",
    ],
    "AC_COOLING": [
        "Severe cooling inefficiency on the {product}. Runs non-stop for hours and barely drops the room by 2 degrees.",
        "The {product} blows lukewarm air instead of cold air. Weak airflow and poor cooling capacity.",
        "Cooling performance degraded rapidly after a month—compressor cycles off before the room gets cool.",
    ],
    "MW_HEATING": [
        "Terrible heating inconsistency on the {product}. Outside of food burns while the center stays ice cold.",
        "The {product} heats unevenly and sometimes runs without warming the food at all. Magnetron issue?",
        "Inconsistent heating power—takes twice as long as expected and leaves cold spots in every meal.",
    ],
}


def _pick_date_in_window(rng: np.random.Generator, end_date: date, days_back_start: int, days_back_end: int) -> date:
    """Pick a random date in [end_date - days_back_start, end_date - days_back_end]."""
    offset = int(rng.integers(days_back_end, days_back_start + 1))
    return end_date - timedelta(days=offset)


def generate_synthetic_reviews(
    num_reviews: int = DEFAULT_NUM_REVIEWS,
    seed: int = DEFAULT_SEED,
    end_date: Optional[date] = None,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic appliance review dataset.

    Args:
        num_reviews: Total number of reviews to generate (minimum 5,000 recommended).
        seed: Random seed for reproducibility.
        end_date: Most recent review date (defaults to DEFAULT_END_DATE).
        output_path: Optional CSV path to save the generated DataFrame.

    Returns:
        DataFrame with required review columns sorted by review_date.
    """
    rng = np.random.default_rng(seed)
    ref_date = end_date or DEFAULT_END_DATE
    records: list[dict] = []
    review_counter = 1

    def add_record(
        prod_id: str,
        prod_name: str,
        category: str,
        rev_date: date,
        rating: int,
        text: str,
        verified: bool,
    ) -> None:
        nonlocal review_counter
        records.append(
            {
                "review_id": f"REV-{review_counter:05d}",
                "product_id": prod_id,
                "product_name": prod_name,
                "product_category": category,
                "review_date": rev_date.isoformat(),
                "customer_rating": int(rating),
                "review_text": text,
                "verified_purchase": bool(verified),
            }
        )
        review_counter += 1

    # 1. Inject deliberate recurring & emerging issue spikes (recent weeks vs baseline)
    # Current week: days_back 0..6 | Previous week: days_back 7..13 | Historical: 14..179
    spike_specs = [
        # WM-500 Water Leakage: huge emerging spike (28 current vs 4 prev vs ~2/wk historical)
        ("PROD-WM500", "WM-500 ProWash", "Washing Machines", "WM_LEAKAGE", 28, 4, 36, 1),
        # WM-500 Excessive Vibration: rising recurring issue (14 current vs 5 prev vs ~3/wk historical)
        ("PROD-WM500", "WM-500 ProWash", "Washing Machines", "WM_VIBRATION", 14, 5, 40, 2),
        # RF-900 Cooling Failure: emerging spike (18 current vs 6 prev vs ~2.5/wk historical)
        ("PROD-RF900", "RF-900 FrostGuard", "Refrigerators", "RF_COOLING", 18, 6, 38, 1),
        # RF-900 Compressor Noise: steady recurring issue
        ("PROD-RF900", "RF-900 FrostGuard", "Refrigerators", "RF_NOISE", 8, 7, 55, 2),
        # DW-400 Water Drainage: emerging spike (15 current vs 5 prev vs ~2/wk historical)
        ("PROD-DW400", "DW-400 AquaJet", "Dishwashers", "DW_DRAINAGE", 15, 5, 35, 1),
        # AC-750 Cooling Inefficiency: emerging uptick (12 current vs 5 prev)
        ("PROD-AC750", "AC-750 ArcticBreeze", "Air Conditioners", "AC_COOLING", 12, 5, 34, 2),
        # MW-250 Heating Inconsistency: steady recurring
        ("PROD-MW250", "MW-250 QuickHeat", "Microwave Ovens", "MW_HEATING", 7, 6, 48, 2),
    ]

    for pid, pname, cat, tmpl_key, cur_cnt, prev_cnt, hist_cnt, max_rating in spike_specs:
        templates = INJECTED_ISSUE_TEMPLATES[tmpl_key]
        for _ in range(cur_cnt):
            txt = rng.choice(templates).format(product=pname)
            d = _pick_date_in_window(rng, ref_date, 6, 0)
            r = int(rng.integers(1, max_rating + 1))
            add_record(pid, pname, cat, d, r, txt, bool(rng.random() < 0.88))
        for _ in range(prev_cnt):
            txt = rng.choice(templates).format(product=pname)
            d = _pick_date_in_window(rng, ref_date, 13, 7)
            r = int(rng.integers(1, max_rating + 1))
            add_record(pid, pname, cat, d, r, txt, bool(rng.random() < 0.88))
        for _ in range(hist_cnt):
            txt = rng.choice(templates).format(product=pname)
            d = _pick_date_in_window(rng, ref_date, 179, 14)
            r = int(rng.integers(1, max_rating + 1))
            add_record(pid, pname, cat, d, r, txt, bool(rng.random() < 0.85))

    # 2. Fill remaining reviews up to num_reviews with realistic distribution
    remaining = max(0, num_reviews - len(records))
    general_aspects = list(GENERAL_COMPLAINT_TEMPLATES.keys())

    for _ in range(remaining):
        pid, pname, cat = PRODUCTS[int(rng.integers(0, len(PRODUCTS)))]
        # Weight recent weeks slightly higher for realistic traffic, across 180 days
        d = _pick_date_in_window(rng, ref_date, 179, 0)
        roll = float(rng.random())
        verified = bool(rng.random() < 0.82)

        if roll < 0.58:
            # Positive review
            txt = rng.choice(POSITIVE_TEMPLATES[cat]).format(product=pname)
            rating = int(rng.choice([4, 5], p=[0.28, 0.72]))
        elif roll < 0.74:
            # Neutral review
            txt = rng.choice(NEUTRAL_TEMPLATES).format(product=pname)
            rating = 3
        elif roll < 0.86:
            # Mixed sentiment review
            txt = rng.choice(MIXED_TEMPLATES).format(product=pname)
            rating = int(rng.choice([2, 3], p=[0.45, 0.55]))
        else:
            # General complaint (Delivery, Installation, Customer Support, Durability)
            aspect = rng.choice(general_aspects)
            txt = rng.choice(GENERAL_COMPLAINT_TEMPLATES[aspect]).format(product=pname)
            rating = int(rng.choice([1, 2], p=[0.65, 0.35]))

        add_record(pid, pname, cat, d, rating, txt, verified)

    df = pd.DataFrame(records)
    df = df.sort_values("review_date", ascending=True).reset_index(drop=True)
    # Re-assign sequential review_ids after chronological sort
    df["review_id"] = [f"REV-{i:05d}" for i in range(1, len(df) + 1)]

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "data" / "reviews.csv"
    generated = generate_synthetic_reviews(output_path=default_out)
    print(f"Generated {len(generated)} synthetic reviews at {default_out}")
