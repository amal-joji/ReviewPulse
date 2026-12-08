# ReviewPulse AI

**Intelligent Customer Feedback Monitoring and Early Warning System**

ReviewPulse AI is a local, zero-API-key, end-to-end customer review intelligence platform built for appliance product quality, engineering, and operations teams. It transforms thousands of unstructured customer reviews into prioritized early-warning alerts, explainable product risk scores, and evidence-based root-cause investigation leads.

---

## Business Problem

Appliance manufacturers receive thousands of online customer reviews across product lines, but manual reading is impossible at scale. As a result, recurring defects (such as water leaks, compressor failures, or drainage clogs) and sudden post-batch quality regressions are often discovered weeks or months too late—after warranty claims and returns have already escalated.

## Proposed Solution

ReviewPulse AI automates the entire feedback-to-action pipeline:
1. **NLP Processing Engine**: Cleans text, detects duplicates, scores sentiment with VADER, extracts multi-aspect complaints, and clusters similar complaints using TF-IDF + K-Means with business-readable labels.
2. **Recurring & Emerging Issue Detector**: Aggregates complaints across Current Week, Previous Week, and Historical Baseline windows, applying zero-baseline safety and minimum-volume guards.
3. **Explainable Product Risk Scoring**: Computes a transparent 0–100 prioritization heuristic from four configurable weights.
4. **Automated Early Warning Engine**: Triggers prioritized alerts separating **detected statistical evidence** from **suggested investigation steps**.
5. **Deterministic Insight Generator**: Produces auditable summaries linked directly to supporting customer reviews.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    A["CSV Input / Synthetic Generator (5,500 Reviews)"] --> B["NLP Engine (Preprocessing, VADER, Aspect Extraction, TF-IDF + K-Means)"]
    B --> C["Issue Detector (Current vs Previous vs Historical Baseline)"]
    C --> D["Risk Engine (0-100 Weighted Heuristic)"]
    C --> E["Alert Engine (Priority Triage & Recommendations)"]
    B --> F["Insights Engine (Deterministic Summaries)"]
    D --> G["Streamlit Multi-Page SaaS Dashboard"]
    E --> G
    F --> G
```

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Frontend Dashboard | Streamlit (Dark Navy Enterprise UI) |
| Backend & Data Processing | Python 3.13, Pandas, NumPy |
| Sentiment Analysis | VADER (`vaderSentiment`) |
| NLP & Clustering | Scikit-learn (`TfidfVectorizer`, `KMeans`) |
| Visualization | Plotly |
| Storage | Local CSV (modular architecture ready for SQL/PostgreSQL) |
| Testing | Pytest |

---

## NLP Methodology

1. **Text Preprocessing (`nlp_engine.py`)**: Lowercasing, punctuation cleanup, whitespace normalization, missing-value handling, and per-product duplicate review flagging (`is_duplicate`).
2. **VADER Sentiment Analysis**: Computes `compound`, `pos`, `neu`, and `neg` scores; classifies reviews into `Positive` ($\ge 0.05$), `Negative` ($\le -0.05$), or `Neutral`.
3. **Aspect-Based Issue Extraction**: Evaluates 10 domain aspects (`Leakage`, `Noise`, `Cooling`, `Heating`, `Delivery`, `Installation`, `Customer Support`, `Durability`, `Product Quality`, `Performance`) with clause-level sentiment so mixed reviews (e.g., *"great cleaning, but water leaks"*) are accurately tagged with multiple aspects.
4. **TF-IDF + K-Means Clustering + Cosine Similarity**: Vectorizes complaint reviews with unigrams/bigrams and groups them via K-Means (`n_clusters` configurable). **Methodology Note:** TF-IDF and K-Means identify textual similarity only; human-readable cluster names are generated separately from top TF-IDF terms and domain aspect lexicons. Cosine similarity to cluster centroids ranks and selects the most representative customer reviews, and small/sparse datasets trigger an explicit warning instead of misleading clusters.

5. **Extractive & Template-Based AI Summarization (`insights_engine.py`)**: Uses TF-IDF centroid cosine similarity to select representative quotes, aggregates aspect frequencies and temporal trends, and formats structured **AI Insights** cards (Issue Summary, Customer Impact, Trend, Recommended Investigation, Prioritization Explanation, Evidence Date Range, Supporting Reviews) without any external LLM or fabricated facts.

---

## Issue Detection Methodology

- **Daily & Weekly Aggregation**: Tracks both daily and weekly complaint velocity per `(product, issue_category)`.
- **Time Horizons** (relative to dataset max date):
  - **Current Week**: Most recent 7 days (`[ref - 6d, ref]`)
  - **Previous Week**: Prior 7 days (`[ref - 13d, ref - 7d]`)
  - **Rolling 4-Week Baseline**: Mean & standard deviation of the 4 prior weeks
- **Multi-Signal Anomaly Detection**:
  - **Rolling Z-Score**: `(current_week - rolling_4wk_mean) / max(rolling_4wk_std, 1.0)`
  - **Isolation Forest**: Multivariate anomaly check across `(current_week_count, rolling_4wk_mean, rolling_z_score, negative_share)` when sufficient history exists (>= 10 issue groups and >= 21 days)
  - **Zero-Baseline & Noise Guard**: Safely handles `0 -> N` without division by zero and enforces `current_week_count >= min_emerging_volume` (default: 5).
- **4-Way Issue Classification**: Differentiates **Sudden Complaint Spike**, **Newly Emerging Issue**, **Persistently Unresolved Issue**, and **Frequently Recurring Issue**.

---

## CSV Upload & Flexible Schema

In **Data Management**, users can download a sample CSV template or upload arbitrary review CSVs. The ingestion layer auto-suggests and allows manual mapping for alternative column names (e.g., `comment`, `feedback`, `product`, `date`, `stars`), normalizes dates and 1–5 ratings, drops empty/invalid rows, deduplicates reviews, and lets users download cleaned data or re-run the entire pipeline (completely replacing demonstration metrics).

---

## Risk Scoring Formula

Each product receives a transparent **0–100 Prioritization Score** computed as a weighted sum of four normalized (0–100) components:

$$\text{Risk Score} = w_f \cdot S_{\text{freq}} + w_n \cdot S_{\text{neg}} + w_s \cdot S_{\text{sev}} + w_g \cdot S_{\text{growth}}$$

- **Complaint Frequency ($w_f = 0.25$)**: Blend of relative complaint volume and product complaint rate.
- **Negative Sentiment ($w_n = 0.25$)**: Proportion of reviews classified as Negative.
- **Issue Severity ($w_s = 0.25$)**: Volume-weighted severity of active issues (`Critical=100`, `High=75`, `Medium=45`, `Low=20`).
- **Recent Growth ($w_g = 0.25$)**: Week-over-week complaint acceleration.

**Classification:** `Low` (0–24), `Medium` (25–49), `High` (50–74), `Critical` (75–100).

> **Disclaimer:** This score is an operational prioritization heuristic for triage—not a clinically or statistically validated probability of physical product failure.

---

## Setup & Execution

```bash
# 1. Navigate to the project directory
cd ReviewPulse-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate synthetic dataset
python generate_data.py

# 4. Run automated tests
python -m pytest tests/ -v

# 5. Launch the Streamlit application
python -m streamlit run app.py
```

---

## Sample Dataset Description

The included `data/reviews.csv` contains **5,500 reproducible synthetic reviews** (`seed=42`) across 10 appliance models in 5 categories (`Washing Machines`, `Refrigerators`, `Dishwashers`, `Air Conditioners`, `Microwave Ovens`). It is **synthetic demonstration data** with deliberately injected recurring issues and recent-week spikes (such as `WM-500 ProWash` water leakage surging from 4 to 28 complaints week-over-week) to validate early warning detection.

---

## Limitations & Future Enhancements

- **Current Limitations**: Lexicon-based aspect extraction may miss novel slang; CSV storage loads data into memory per session; insights are deterministic/rule-based rather than generative LLM prose.
- **Scaling to Real-Time Production**:
  - **Ingestion APIs & Queues**: Stream incoming reviews from e-commerce/CRM webhooks into Kafka or AWS SQS.
  - **Database Layer**: Replace CSV I/O with PostgreSQL (structured reviews, alerts, audit logs) + pgvector for semantic similarity search.
  - **Scheduled Processing**: Run incremental NLP & anomaly detection jobs every 15–60 minutes via Airflow/Prefect, pushing Critical alerts to Slack, Jira, or Kinaxis supply-chain quality workflows.
