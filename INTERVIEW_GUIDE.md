# ReviewPulse AI — Kinaxis Case-Study Interview Guide

## 1. Project USP (Unique Selling Proposition)
ReviewPulse AI bridges the gap between raw, noisy customer feedback and **supply-chain / product-quality action**. Unlike generic sentiment dashboards that only show star-rating averages, ReviewPulse AI:
- Runs **100% locally** with zero paid API keys or external LLM dependencies.
- Separates **aspect-level complaints** (e.g., *great cleaning, but water leaks*) from overall review polarity.
- Guards against **small-baseline false alarms** using minimum-volume gates, rolling 4-week Z-scores, and Isolation Forest anomaly detection.
- Clearly distinguishes **observed statistical evidence** from **suggested root-cause investigations**, with every insight traceable to exact customer reviews.

## 2. Business Problem
Appliance manufacturers receive thousands of online reviews across retail channels. Manual triage is too slow, causing recurring manufacturing defects (leaking inlet valves, noisy compressors, clogged drain pumps) and post-batch quality regressions to be identified weeks after warranty claims and returns have already spiked.

## 3. Architecture Explanation
Modular Python architecture with strict separation of concerns:
- `generate_data.py`: Reproducible synthetic dataset (`seed=42`, 5,500 reviews) with injected recurring defects and recent-week spikes.
- `nlp_engine.py`: Text cleaning, duplicate detection, VADER sentiment, 10-aspect extraction, TF-IDF + K-Means clustering, and cosine-similarity representative selection.
- `issue_detector.py`: Daily/weekly aggregation, rolling 4-week baselines, Z-score & Isolation Forest anomaly detection, and 4-way issue classification.
- `risk_engine.py`: Explainable 0–100 weighted heuristic (`Low`, `Medium`, `High`, `Critical`).
- `alert_engine.py`: Prioritized alert generation with domain-specific investigation guidance.
- `insights_engine.py`: Deterministic extractive summarization + structured business intelligence cards.
- `utils.py` + `pages/1..7`: Dark-navy Streamlit SaaS UI with flexible CSV column mapping and full export support.

## 4. End-to-End Data Pipeline
`CSV Input / Synthetic Generator` → `Column Mapping & Cleaning (dedup, date/rating normalization)` → `VADER Sentiment + Multi-Aspect Extraction` → `TF-IDF + K-Means Clustering + Cosine Similarity` → `Time-Windowed Issue & Anomaly Detection` → `Product Risk Scoring + Alert Engine + Extractive AI Insights` → `Interactive Plotly Dashboard & CSV Exports`.

## 5. Why TF-IDF Was Chosen
- Fast, deterministic, interpretable, and zero-cost locally (no GPU or API calls required).
- Downweights common boilerplate words (*"machine", "bought", "used"*) and surfaces high-signal defect terms (*"leakage", "gasket", "compressor", "drainage"*) with unigrams + bigrams (`ngram_range=(1, 2)`).
- Directly inspectable centroids allow business-readable cluster labeling.

## 6. Why K-Means Was Chosen
- Scales linearly ($O(n \cdot k \cdot d)$) on sparse TF-IDF matrices, making real-time re-clustering via the UI slider instantaneous.
- Produces explicit cluster centroids, enabling **cosine similarity** ranking to pick the most representative customer reviews for each cluster.
- Note: TF-IDF + K-Means identify *textual similarity*, not semantic understanding; human-readable labels are generated separately from top TF-IDF terms + domain aspect lexicons.

## 7. Sentiment Analysis vs. Aspect-Based Sentiment Analysis (ABSA)
- **Document-Level Sentiment Analysis** (VADER compound score) assigns one polarity (`Positive`, `Neutral`, `Negative`) to the entire review. A mixed review (*"Cleans great, but leaks water everywhere"*) often averages out to `Neutral` or `Positive`, hiding the defect.
- **Aspect-Based Sentiment Analysis (ABSA)** splits the review into clauses, identifies specific product aspects (`Performance`, `Leakage`, `Noise`, `Delivery`, etc.), and scores sentiment **per aspect** without diluting negative clauses.

## 8. How Recurring Issues Are Detected
Complaints are grouped by `(product_id, issue_category)`. Groups meeting `total_complaints >= min_recurring_volume` (default 5) are flagged as recurring, and products with $\ge 2$ active issues are surfaced as **Multi-Issue Products**.

## 9. How Emerging Issues Are Detected
1. **Windowed Aggregation**: Compares Current Week (last 7 days) vs. Previous Week (days -14 to -7) vs. Rolling 4-Week Baseline.
2. **Minimum-Volume Guard**: Requires `current_week_count >= min_emerging_volume` (default 5) so `0 -> 1` or `1 -> 2` never triggers false alarms.
3. **Multi-Signal Trigger**: Fires when WoW % increase $\ge$ threshold, vs-baseline % $\ge$ threshold, or `rolling_z_score >= 2.0`, corroborated by Isolation Forest when history is sufficient ($\ge 10$ groups, $\ge 21$ days).
4. **Status Differentiation**: Separates *Sudden Complaint Spike*, *Newly Emerging Issue*, *Persistently Unresolved Issue*, and *Frequently Recurring Issue*.

## 10. How Product Risk Scores Are Calculated
A transparent 0–100 heuristic combining four normalized (0–100) components (default 25% each, user-configurable):
- **Complaint Frequency**: Blend of relative complaint volume and product complaint rate.
- **Negative Sentiment**: Proportion of Negative reviews.
- **Issue Severity**: Volume-weighted severity of active issues (`Critical=100, High=75, Medium=45, Low=20`).
- **Recent Growth**: Week-over-week complaint acceleration.
Explicitly labeled as an **operational prioritization heuristic**, not a validated failure probability.

## 11. How AI Summaries Are Generated
Uses a **100% local extractive + template approach**:
1. Computes TF-IDF centroid cosine similarity within each issue/cluster to extract the most representative original customer reviews.
2. Extracts top frequent domain terms and affected aspects.
3. Populates structured templates covering *Observed Evidence*, *Customer Impact*, *Trend*, *Recommended Investigation*, and *Prioritization Explanation*—never fabricating numbers or claiming external LLM usage.

## 12. Limitations & Future Enhancements
- **Limitations**: Lexicon-based aspect matching can miss novel slang; CSV/session storage is single-node in-memory; K-Means assumes spherical clusters and requires specifying $k$.
- **Future Enhancements**: Streaming ingestion (Kafka/SQS), PostgreSQL + pgvector persistence, optional local/enterprise LLM summarization for executive briefs, and automated Jira/Kinaxis quality-workflow webhooks.

---

## 13. 20 Technical Interview Questions & Detailed Answers

1. **Why did you use VADER instead of a transformer like BERT/RoBERTa?**
   VADER is rule- and lexicon-based, runs in milliseconds on CPU without model downloads or GPUs, handles negations/intensifiers/punctuation well on short review text, and is fully deterministic for a local zero-API-key deployment.
2. **How do you handle mixed-sentiment reviews where VADER's overall score is Positive or Neutral?**
   We split reviews into clauses on punctuation and contrast conjunctions (`but`, `however`, `yet`, `although`), score each clause mentioning an aspect, and take the minimum (most negative) clause score when any clause is negative ($\le -0.05$) so defects are not diluted.
3. **Why did a low-rating review sometimes get classified as Positive by VADER, and how did you fix it?**
   Phrases like *"huge mess and safety hazard"* contain words VADER scores positively (*"huge"*, *"safety"*). We incorporated `customer_rating <= 2` as a fallback signal in `extract_aspects` and `is_complaint` so 1–2 star defect reviews are never discarded as `"No Issue / Positive"`.
4. **How does TF-IDF work mathematically?**
   $\text{TF-IDF}(t, d) = \text{tf}(t, d) \times \log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$ (with L2 normalization in Scikit-learn). It rewards terms frequent in a specific complaint but rare across all complaints.
5. **Why include bigrams (`ngram_range=(1, 2)`) in TF-IDF?**
   Single words like *"water"* or *"control"* are ambiguous; bigrams like *"inlet valve"*, *"drain pump"*, *"cold spots"*, and *"control board"* capture exact failure modes.
6. **How do you prevent K-Means from outputting meaningless `"Cluster 0"` labels?**
   Each cluster centroid's top TF-IDF terms are scored against our 10 domain aspect vocabularies, mapped to a business label (e.g., `Water Leakage, Seals & Drainage`), and appended with the top 2 distinguishing TF-IDF terms.
7. **How do you select representative reviews for each cluster?**
   We compute `cosine_similarity` between every review's TF-IDF vector and its assigned K-Means centroid, then rank descending to surface the most central, representative customer quotes.
8. **What happens if a user uploads a very small or sparse dataset?**
   `cluster_reviews` checks for $< 6$ eligible reviews or $< 5$ vocabulary terms and returns an explicit `clustering_warning` rather than forcing misleading clusters.
9. **How do you handle zero baselines in week-over-week percentage calculations?**
   When `previous_week_count == 0`, we avoid `ZeroDivisionError` by setting `wow_pct_change = None`, flagging `is_zero_baseline = True`, formatting `wow_display = "New (+N vs 0)"`, and requiring `current_week_count >= min_emerging_volume`.
10. **Why combine Rolling Z-Score with Isolation Forest?**
    Rolling Z-Score is univariate and transparent for single time-series spikes (`(cur - mean) / max(std, 1)`), while Isolation Forest is multivariate across `(current_week, rolling_mean, z_score, negative_share)` to catch unusual combinations when sufficient history ($\ge 10$ groups, $\ge 21$ days) exists.
11. **Why is `max(rolling_4wk_std, 1.0)` used in the Z-score denominator?**
    If a product had identical counts (e.g., `0, 0, 0, 0` or `2, 2, 2, 2`) over 4 weeks, `std == 0`. Flooring the denominator at `1.0` prevents division by zero and avoids infinite Z-scores on minor fluctuations.
12. **How do you ensure user-configurable risk weights always produce a 0–100 score?**
    `RiskWeights.normalized()` divides each non-negative weight by their sum (defaulting to equal `0.25` weights if all are zero), and each sub-score is bounded to `[0, 100]`.
13. **How does flexible CSV column mapping work?**
    `suggest_column_mapping` normalizes uploaded headers and matches against `COLUMN_ALIASES` (`comment`, `product`, `date`, `stars`, etc.), while `apply_column_mapping_and_clean` validates mandatory fields, parses/clips ratings, drops invalid dates/empty text, deduplicates, and auto-generates missing optional IDs.
14. **How do you prevent Streamlit from re-running VADER and TF-IDF on every slider move?**
    Processed NLP results are cached in `st.session_state["pipeline_state"]`; threshold/weight adjustments call `recompute_from_thresholds()` which only re-runs issue detection, risk scoring, and alerts.
15. **How do you handle duplicate reviews?**
    We normalize text (lowercase, strip punctuation/whitespace) and check duplicates per product (`product_id`/`product_name` + `clean_text`). In Data Management, users can also strip duplicates during ingestion.
16. **How would you evaluate clustering quality in production?**
    Using Silhouette Score, Davies-Bouldin Index, and human-in-the-loop purity checks against labeled QA defect tickets.
17. **What are the limitations of K-Means on text?**
    K-Means uses Euclidean distance on L2-normalized TF-IDF vectors (equivalent to cosine distance ordering), requires $k$ upfront, and forces every point into a cluster even if it is an outlier.
18. **How would you upgrade aspect extraction if compute/latency budget increased?**
    Replace lexicon matching with a fine-tuned DeBERTa/DistilBERT multi-label aspect classifier or sentence-transformer embeddings (`all-MiniLM-L6-v2`) with HDBSCAN for density-based clustering.
19. **How do you prevent data leakage or stale synthetic metrics after CSV upload?**
    `run_full_pipeline` replaces `st.session_state["pipeline_state"]` atomically and sets `is_synthetic_demo = False`, triggering `st.rerun()` so every page reads exclusively from the uploaded dataset.
20. **How did you test edge cases?**
    With `pytest` covering empty DataFrames, invalid dates, zero-baseline small-volume suppression, mixed-sentiment reviews, flexible CSV mapping, small-dataset clustering warnings, and full pipeline replacement.

---

## 14. 10 Business & Scenario-Based Interview Questions & Answers

1. **How does ReviewPulse AI align with Kinaxis's supply-chain and operations focus?**
   Early detection of product defects in customer reviews acts as an upstream demand-and-quality sensing signal—allowing supply-chain planners to quarantine affected supplier lots, adjust spare-parts safety stock, and prevent cascading warranty backlogs.
2. **A product jumps from 0 complaints last week to 2 complaints this week (+∞%). Should it trigger a Critical Alert?**
   No. Mathematically large percentage jumps from tiny baselines create alert fatigue. ReviewPulse AI enforces a configurable `min_emerging_volume` (default 5) before flagging an issue as emerging.
3. **Why show "Suggested Investigation" instead of claiming the AI found a confirmed physical defect?**
   Customer reviews are noisy symptoms, not engineering root-cause proof. Distinguishing **Observed Statistical Evidence** from **Suggested Investigation** maintains engineering credibility and avoids false recalls.
4. **How would a VP of Quality use this dashboard in a 3-minute weekly review?**
   Start on **Executive Overview** for fleet health & product risk ranking, jump to **Early Warning Center** to triage Critical/High alerts, open **AI Insights** for the evidence summary & impact, and assign the suggested investigation to the engineering lead.
5. **What if a product has high ratings overall (4.3 stars) but a sudden spike in 1-star leakage reviews?**
   Cumulative ratings lag behind recent defects. Our **Current Week vs. Rolling 4-Week Baseline** and **Recent Growth** risk factor surface the surge immediately before the overall star rating drops.
6. **How do you prioritize between a high-volume steady issue (e.g., noisy fan) and a lower-volume safety hazard (e.g., water leakage)?**
   Our **Risk Score** weights both **Issue Severity** and **Recent Growth**, and users can adjust the weights live in the Early Warning Center to match their risk tolerance.
7. **Why separate "Persistently Unresolved Issue" from "Sudden Complaint Spike"?**
   A *Sudden Spike* points to a recent batch/firmware/carrier change requiring immediate containment, whereas a *Persistently Unresolved Issue* indicates a chronic design or service-process gap requiring a structural engineering fix.
8. **How do you handle a retail partner sending a CSV with completely different column names?**
   The **Data Management** page auto-detects common aliases (`comment`, `product`, `date`, `stars`) and provides interactive column-mapping dropdowns, cleaning, and validation before running the pipeline.
9. **What if an executive asks "Why is WM-500 ranked #1 Critical Risk?"**
   **Product Intelligence** decomposes the exact 0–100 score into its 4 factors (Complaint Frequency, Negative Sentiment, Issue Severity, Recent Growth) and links directly to the supporting customer reviews.
10. **How would you scale ReviewPulse AI across 500,000+ monthly reviews globally?**
    Move ingestion to Kafka/SQS, persist reviews and alerts in PostgreSQL, run incremental NLP + anomaly jobs on a schedule (Airflow/Prefect), and integrate Critical alerts with Slack, Jira, and Kinaxis RapidResponse workflows.
