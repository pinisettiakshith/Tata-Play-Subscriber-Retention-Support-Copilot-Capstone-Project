# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data engineering, predictive machine learning, customer segmentation, and retrieval-augmented generation (RAG) system built to address three recurring retention bottlenecks:
1. **Trusted Data Foundation (Part A):** Audits and cleans raw subscriber and recharge CSV exports without leaking target-window information or imputing missing values prematurely, persisting the clean tables into a normalized SQLite database (`data/tataplay.db`) queried with SQL window functions and joins.
2. **Cost-Sensitive Churn Prediction (Part B):** Trains leak-free scikit-learn pipelines (`ColumnTransformer` + `LogisticRegression` / `RandomForestClassifier`) using 5-fold stratified cross-validation and optimizes alert thresholds directly against business misclassification costs (INR 1,200 false negative vs. INR 300 false positive).
3. **Segmentation & Revenue at Risk (Part C):** Segments subscribers via K-means clustering, models expected next-cycle spend using regularized regression (`Ridge` and `Lasso`) to handle severe viewing-metric collinearity, and ranks at-risk subscribers by expected revenue loss (`churn_probability × predicted_next_recharge_inr`).
4. **Support & Retention Copilot (Part D):** Implements a resilient chat-completion client with exponential backoff (`llm_client.py`), zero-shot and few-shot ticket classifiers, Pydantic-validated structured extraction with self-correction retries, a cosine-similarity ChromaDB policy RAG assistant with rejection thresholding, and an automated retention-brief generator (`copilot.py`).

---

## Reproduce

1. `python -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python llm_client.py`
9. `python part_d_pipelines.py`
10. `python copilot.py`

*(Environment note: Tested with Python 3.11, `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`, and `joblib==1.6.0`.)*

---

## Part A

### Raw Table Audit (`subscribers.csv` & `recharges.csv`)

* **`subscribers.csv`:** 2,415 rows × 17 columns (`int64`, `float64`, `object`/`str`).
  * Exact duplicate rows: **15** (2,400 distinct `subscriber_id`).
  * Missing values: `age` has **99** blanks (4.10%), `payment_mode` has **116** blanks (4.80%), and `next_cycle_recharge_inr` has **516** blanks (21.37% — expected for churned accounts). All other columns have 0 missing values.
  * Domain anomalies: **6** `age` values outside 10–100 (`0`, `-1`, `150`, `999`), **22** distinct raw `city` spellings, and **6** distinct raw `auto_renew` spellings.
* **`recharges.csv`:** 13,055 rows × 6 columns (`object`/`str`).
  * Exact duplicate rows: **60** (12,995 distinct `recharge_id`).
  * Missing values: **0** raw nulls across all 6 columns.
  * Domain anomalies: **366** `amount_inr` entries formatted as strings (e.g., `"INR 499"`), **6** distinct raw `status` spellings, and **10** orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

### Cleaning Rules & No-Imputation Policy

No missing values were imputed in Part A so that training-set statistics (such as median age or most-frequent payment mode) are computed strictly after the train/validation/test split in Part B, preventing data leakage from validation or test rows into training transformations.

| Table | Cleaning Rule Applied | Rows / Values Changed | Resulting State |
| :--- | :--- | :--- | :--- |
| `subscribers` | Drop exact duplicate rows | 15 rows removed | 2,400 unique subscribers |
| `subscribers` | Trim whitespace, ignore case, and map city aliases (`Bangalore`→`Bengaluru`, `Bombay`→`Mumbai`, `Madras`→`Chennai`, `Calcutta`→`Kolkata`, `New Delhi`→`Delhi`, `Hyd`→`Hyderabad`) | 907 city strings standardized | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| `subscribers` | Normalize `auto_renew` (`Y`/`yes`→`Yes`, `N`/`no`→`No`) | 720 values standardized | `No`: 1,355 / `Yes`: 1,045 |
| `subscribers` | Convert impossible `age` values (`< 10` or `> 100`) to `NaN` | 6 values converted to `NaN` | 104 missing `age`, 114 missing `payment_mode`; 514 churned (21.42%) |
| `recharges` | Drop exact duplicate rows | 60 rows removed | 12,995 rows |
| `recharges` | Remove orphan `subscriber_id` rows absent from `subscribers` | 10 rows removed | 12,985 valid recharge rows |
| `recharges` | Lower-case `status` | 2,908 strings standardized | `success`: 11,442, `failed`: 1,422, `pending`: 121 |
| `recharges` | Parse `amount_inr` as integer; rebuild non-numeric entries from subscriber `monthly_recharge_inr` | 364 values rebuilt | Total successful recharge amount: **INR 6,457,573** |

### SQL Query Results (`sql/queries.sql`)

* **Q1 — Revenue by Plan (Successful Recharges):**
  | Plan Name | Total Revenue (INR) | Average Recharge (INR) | Distinct Subscribers |
  | :--- | ---: | ---: | ---: |
  | Premium | 1,471,199 | 860.35 | 339 |
  | Standard | 1,323,622 | 492.60 | 559 |
  | Standard HD | 1,283,471 | 645.61 | 407 |
  | Premium Plus | 1,262,398 | 1,075.30 | 228 |
  | Basic | 782,554 | 326.61 | 493 |
  | Basic Lite | 334,329 | 224.83 | 298 |
  *(Confirmed via pandas `groupby`: Premium sum = 1,471,199, mean = 860.35, distinct subscribers = 339.)*

* **Q2 — Subscribers Without Any Successful Recharge:**
  * **76 subscribers** have zero successful recharges, of whom **68 have `tenure_months = 0`**.
  * An `INNER JOIN` requires matching keys in both tables, so subscribers with no successful rows in `recharges` have no join partner and are silently dropped from the result set. Using a `LEFT JOIN` preserves all rows from `subscribers` and exposes non-matching accounts via `NULL` recharge fields.

* **Q3 — Within-City Spend Rankings:**
  * Count of subscribers with `RANK() = 1` per city: **Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4** (whereas `ROW_NUMBER() = 1` always returns exactly **1** subscriber per city).
  * First four rows for **Kolkata**:
    * `TP00074`: INR 6,876 (`RANK` = 1, `DENSE_RANK` = 1, `ROW_NUMBER` = 1)
    * `TP00917`: INR 6,876 (`RANK` = 1, `DENSE_RANK` = 1, `ROW_NUMBER` = 2)
    * `TP00143`: INR 6,582 (`RANK` = 3, `DENSE_RANK` = 2, `ROW_NUMBER` = 3)
    * `TP01355`: INR 6,582 (`RANK` = 3, `DENSE_RANK` = 2, `ROW_NUMBER` = 4)
  * To identify "the top spender per city" (including ties for first place), use `RANK()` (or `DENSE_RANK()`, which gives the same `= 1` set) because `ROW_NUMBER()` arbitrarily breaks ties and drops tied top spenders, while `DENSE_RANK()` and `RANK()` differ only on subsequent ranks after a tie.

* **Q4 — Running Total for `TP00010`:**
  * **5 successful recharge rows**, with the cumulative `running_total_inr` ending at **INR 2,490**.

---

## Part B

### Problem Framing & Class Balance

| Framing Dimension | Specification |
| :--- | :--- |
| **Decision Driven** | Whether to proactively trigger a retention intervention for a subscriber before the April 2026 billing cycle. |
| **Actor & Action** | The Retention Desk contacts flagged subscribers with targeted policy offers (auto-renew setup call/grace period, 15% loyalty discount, or 2-month free add-on) instead of taking no proactive action. |
| **Target Column** | `churned` (1 = cancelled in April 2026, 0 = retained). |
| **Target Type** | Binary category (`0` / `1`), observed after the `2026-03-31` feature cutoff. |
| **Misclassification Cost** | False Negative (missed churner) = **INR 1,200** lost revenue; False Positive (needless retention offer) = **INR 300** offer cost (4:1 cost asymmetry). |

* **Class Balance:** **514 churned out of 2,400 subscribers (21.42%)**; `recency_days` is missing for **76 subscribers** with no successful recharges.
* **Three-Way Split:** Stratified split produces **1,440 training rows (308 churners)**, **480 validation rows (103 churners)**, and **480 test rows (103 churners)**. The training set fits model parameters and preprocessing statistics, the validation set compares models, tunes hyperparameters, and selects the cost-optimal probability threshold, and the test set is held out until the very end for a single unbiased evaluation.

### Data Leakage & Leak-Free Preprocessing

* **Post-Cutoff Leakage Columns:** `closure_request_logged` (recorded while the subscriber is actively leaving during the label window) and `next_cycle_recharge_inr` (known only after the April 2026 cycle completes).
* **Leakage Experiment (Validation Set):**
  * **With leakage columns:** Accuracy = **0.983**, Churn F1 = **0.961**
  * **Without leakage columns:** Accuracy = **0.821**, Churn F1 = **0.514**
  * The leaky model achieves an artificial 0.961 F1 because it relies on closure logs and next-cycle payment outcomes that do not exist when predicting churn in advance. Shipping this model would fail completely in production because those fields are unavailable at inference time.
* **Leak-Free `ColumnTransformer`:** Fit strictly on the 1,440 training rows (`0` NaNs remaining after transform):
  * Output feature count: **31 columns**
  * Learned median `age` (train): **38.0**
  * Scaler mean `tenure_months` (train): **22.65** vs. full-data mean: **22.46** (they differ because the 1,440-row training sample is a random 60% subset rather than all 2,400 rows, ensuring zero test/validation distribution leakage).

### Baselines, Depth Sweep & 5-Fold Cross-Validation

* **Validation Benchmarks:**
  * Majority-class baseline (predict always stays): Accuracy = **0.785**, Churn F1 = **0.000**
  * Default `LogisticRegression(max_iter=1000)`: Accuracy = **0.833**, Precision = **0.646**, Recall = **0.495**, F1 = **0.560**
  * Unrestricted `DecisionTreeClassifier(random_state=42)`: Train Accuracy = **1.000**, Validation F1 = **0.462**
  * Default `RandomForestClassifier(n_estimators=100, random_state=42)`: Train Accuracy = **1.000**, Validation F1 = **0.514**
* **Decision Tree Depth Sweep (`max_depth` 1 to 10):**
  * Training accuracy rises monotonically from **0.815** at depth 1 to **0.957** at depth 10, while validation F1 peaks around depth 6 (**0.545**) before declining to **0.440** at depth 10.
  * The widening gap between rising training accuracy and falling validation F1 demonstrates overfitting as the tree memorizes training noise. Because greedy recursive splitting selects locally optimal cuts at each node without global lookahead, deep branches isolate small, noisy pockets of training observations that do not generalize.
* **GridSearchCV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring="f1"`):**
  * Grid sizes: Logistic Regression evaluated **5 combinations (25 fits)**; Random Forest evaluated **45 combinations (225 fits)**.
  * **Logistic Regression:** Best `clf__C = 100`, Mean CV F1 = **0.507** (std **0.035**).
  * **Random Forest:** Best `clf__max_depth = 8, clf__max_features = 5, clf__n_estimators = 100`, Mean CV F1 = **0.434** (std **0.060**).
  * Logistic Regression is more consistent across folds (lower standard deviation: 0.035 vs. 0.060), which matters because lower fold-to-fold variance reduces the risk that the chosen model's performance degrades unexpectedly when deployed on new monthly cohorts.

### Cost-Based Thresholding & Final Test Evaluation

* **Validation Cost Optimization:**
  * **Random Forest:** Optimal threshold = **0.30**, Validation Cost = **INR 51,900**
  * **Logistic Regression:** Optimal threshold = **0.20**, Validation Cost = **INR 56,400**
* **Single Test-Set Evaluation (480 subscribers, 103 churners):**
  | Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
  | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | No Action Baseline | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
  | Offer Everybody Baseline | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
  | **Random Forest (Selected)** | **0.30** | **311** | **66** | **29** | **74** | **0.529** | **0.718** | **0.609** | **54,600** |
  | Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
* **Model Selection Justification:** Based strictly on the lower validation cost (INR 51,900 vs. INR 56,400), **Random Forest (`max_depth=8, max_features=5, n_estimators=100`, threshold `0.30`)** was selected. On the test set, it achieves a cost of **INR 54,600** (44.2% of the INR 123,600 no-action cost, well below the 60% ceiling), **0.718 recall** (bar ≥ 0.55), and **0.609 F1** (bar ≥ 0.50). While Logistic Regression offers slightly simpler linear log-odds coefficients for non-technical stakeholders, Random Forest captures non-linear interaction effects (such as high support calls combined with disabled auto-renew) with much higher precision (0.529 vs. 0.457), avoiding 36 unnecessary retention calls on the test set while remaining explainable via global feature importances.

### Feature Drivers & Leakage Guarantee

* **Top 5 Random Forest Importances:**
  1. `num__support_calls_90d` (**0.203**): Frequent recent support calls are the strongest signal of unresolved dissatisfaction and imminent churn.
  2. `num__recency_days` (**0.091**): Longer gaps since the last successful payment indicate lapsed billing engagement.
  3. `num__tenure_months` (**0.084**): Newer subscribers have significantly higher early-lifecycle attrition risk than established customers.
  4. `cat__auto_renew_No` (**0.078**): Subscribers without auto-renew face monthly manual payment friction.
  5. `num__hours_watched_per_week` (**0.067**): Lower weekly viewing hours reflect weaker product habit and engagement.
* **Logistic Regression Coefficient Signs:** `num__support_calls_90d` (**+1.07**, increases churn odds), `num__tenure_months` (**−0.51**, reduces churn odds), and `num__n_failed_6m` (**+0.21**, payment failures increase churn odds).
* **Data Hygiene & Execution Order:** No imputer, scaler, encoder, or threshold search ever accessed test-set rows. Execution proceeded strictly in order: (1) stratified 60/20/20 split, (2) preprocessing + 5-fold CV fit exclusively on `train` (1,440 rows), (3) threshold search and model selection exclusively on `val` (480 rows), and (4) single final evaluation and export (`outputs/churn_model.joblib` and `outputs/test_scores.csv`) on `test` (480 rows).

---

## Part C

### K-Means Segmentation & Profiling

| K | Inertia | Silhouette Score |
| :---: | ---: | :---: |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| **4** | **2193.9** | **0.340** |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

* **Choice of K = 4:** Increasing $K$ from 2 to 8 mechanically reduces inertia because adding centroids shrinks within-cluster Euclidean distances (in the limit $K=N$, inertia reaches 0). Meanwhile, $K=2$ achieves the highest silhouette score (0.420) simply by splitting the population into two coarse halves (high-tier vs. low-tier), which is too broad for differentiated retention campaigns. Selecting **$K=4$** captures the major elbow reduction in inertia while separating actionable subscriber personas.
* **Segment Profiles (`K = 4`, note that raw cluster IDs are arbitrary unordered labels):**
  | Segment Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
  | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
  | **Premium** | 480 | 35.1 | 33.8 | 942.10 | 11.0% | Priority technician dispatch & VIP loyalty perks |
  | **At-Risk** | 784 | 6.3 | 13.5 | 448.20 | 33.2% | Proactive onboarding check-ins & auto-renew incentives |
  | **Loyal Standard** | 593 | 34.4 | 20.9 | 501.40 | 14.8% | Targeted HD or sports add-on upsell bundles |
  | **Budget Light** | 543 | 20.8 | 7.2 | 275.60 | 23.0% | Low-cost regional pack retention offers |
* **Hand-Calculated New Subscriber Assignment (`tenure=4`, `hours=15`, `recharge=520`):** Scaling with the fitted `StandardScaler` and computing Euclidean distances to each standardized centroid places the subscriber closest to the **At-Risk** centroid at distance **0.15** (next nearest centroid at distance **1.71**), matching `kmeans.predict` exactly.

### Collinearity & Regularized Spend Regression

* **Viewing-Metric Correlation Pairs with $|r| > 0.90$:**
  * `hours_watched_per_week` – `hd_hours_per_week`: **0.979**
  * `hours_watched_per_week` – `sports_hours_per_week`: **0.947**
  * `hours_watched_per_week` – `channels_watched`: **0.938**
  * `hd_hours_per_week` – `sports_hours_per_week`: **0.927**
  * `hd_hours_per_week` – `channels_watched`: **0.921**
  *(Note: `sports_hours_per_week` – `channels_watched` is **0.891**, below the 0.90 cutoff.)*
* **Next-Cycle Spend Model Results (Active subscribers `churned = 0`: 1,508 train / 378 test):**
  | Model | Best Alpha | CV $R^2$ | Test $R^2$ | Test MAE (INR) | Test RMSE (INR) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | Linear Regression (OLS) | — | — | 0.993 | 19.85 | 24.92 |
  | Ridge Regression | 0.01 | 0.993 | 0.993 | 19.85 | 24.92 |
  | Lasso Regression | 0.10 | 0.993 | 0.993 | 19.84 | 24.91 |
* **Lasso Feature Selection & Coefficient Stability:**
  * Lasso (`alpha = 0.1`) shrinks **`tenure_months`**, **`hours_watched_per_week`**, and **`channels_watched`** to **exact zero**. Because `hours_watched_per_week` and `channels_watched` are over 92% correlated with `hd_hours_per_week` and `sports_hours_per_week` (which directly drive the spend formula), Lasso's $L_1$ penalty eliminates redundant predictors to reduce model complexity without sacrificing $R^2$.
  * Across five 80% training subsamples, the population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient is **1.95** for unregularized Linear Regression versus **0.90** for `Ridge(alpha=30)`. This instability shows that individual OLS weights cannot be trusted causally when features are strongly collinear, because small sample perturbations cause large offsetting swings between correlated coefficients.

### Revenue at Risk Priority List (`outputs/retention_priority.csv`)

* Combining test-set churn probabilities with best-Ridge predicted next-cycle spend yields a top-15 priority list with a combined revenue at risk of **INR 11,482.50**, of whom **12 of 15 (80.0%) actually churned** (nearly 4× the 21.4% base rate).
* *Methodological note:* Because this ranked list is constructed from held-out test-set subscribers whose April 2026 outcomes are already recorded, it serves as an offline demonstration of prioritization lift rather than a live forward-looking forecast.

---

## Part D

### Task 1 — Resilient Chat API Client (`llm_client.py`)

* **Live Endpoint Switch:** Setting `LLM_MODE=live` and `OPENROUTER_API_KEY=<key>` in `.env` routes `call_llm` to `requests.post` against the live OpenRouter URL without changing calling code; by default, requests route offline to `mock_llm.post`.
* **Client Verification Results:**
  * **(a) Error handling:** Missing `Authorization` header raises `LLMAPIError` on HTTP **401**; invalid endpoint URL raises `LLMAPIError` on HTTP **404** without retrying.
  * **(b) Truncation detection:** Requesting `max_tokens=3` returns `finish_reason="length"` and logs a truncation warning.
  * **(c) Statelessness:** Asking `"What is my name?"` alone returns `"I do not know your name."`, whereas passing the prior turn `"My name is Asha."` in `messages` returns `"Your name is Asha."`.
  * **(d) Rate-limit retry recovery:** Running 30 sequential requests triggers exactly **3** HTTP 429 responses (on calls 9, 18, and 27), all recovered via exponential backoff (`0.05s × 2^n`), completing in **33 total `post()` calls**.

### Task 2 — Prompt Design & Few-Shot Ticket Classification

| Prompt Strategy | Valid Labels (of 146) | Correct Predictions | Accuracy | Recovered 429s |
| :--- | :---: | :---: | :---: | :---: |
| Weak Prompt | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong Zero-Shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| **Few-Shot (13 examples)** | **146 / 146** | **142 / 146** | **97.26%** | **18** |

* **Error Analysis of the 4 Remaining Misclassifications:** All four tickets missed by few-shot prompting are **dual-intent (mixed) tickets** that mention a secondary issue alongside the primary intent (e.g., *"I want to cancel my subscription because the picture keeps freezing"* or *"I do not want to cancel, but there is no signal since last night"*). Adding explicit precedence rules in the system prompt (e.g., *"Always prioritize explicit cancellation or plan-change requests over background technical complaints, and treat negated cancellation phrases as non-cancellation"*) together with multi-intent contrast examples in the few-shot block would resolve these edge cases.
* **Chain-of-Thought (CoT) Trade-off:** CoT prompting is worthwhile on complex multi-step arithmetic, policy eligibility trees, or multi-hop reasoning tasks where intermediate deduction prevents logic errors, but it is unnecessary here because single-intent support ticket routing is a straightforward lexical classification task where extra reasoning tokens would inflate latency and cost without improving accuracy.

### Task 3 — Pydantic Structured Extraction & Self-Correction Loop

* **Pydantic v2 Validation Demo:**
  * `urgency="3"` is automatically coerced to integer `3` (`int`).
  * `urgency=9` raises `ValidationError` on field `('urgency',)` (`less_than_equal`).
  * `category="refund"` raises `ValidationError` on field `('category',)` (`literal_error`).
* **150-Ticket Extraction Run (`outputs/ticket_extractions.jsonl`):**
  * **Valid on 1st attempt:** **118** | **Valid after 1 retry:** **28** | **Routed to `manual_review`:** **4** (the four unreadable `"..."` tickets).
  * **First-attempt failure breakdown (32 total):** **16 non-JSON responses** (12 wrapped in conversational prose + 4 unreadable tickets) and **16 valid JSON objects violating schema constraints** (6 with `urgency=7` and 10 with `category="Billing Issue"`).
  * **Recovered 429 rate limits:** **23** | **Among 146 valid records:** **31** have `wants_refund=True` and **75** have `subscriber_id=null`.
  * **Production handling:** In production, `manual_review` records are pushed to a human support triage queue alongside the raw ticket text and error log, while valid records with `subscriber_id=null` are matched against caller phone/account metadata from the CRM before ticket creation.

### Task 4 — Policy RAG Assistant (`outputs/rag_eval.csv`)

* **Chunking (`size=400, overlap=60`):** Produces **13 total chunks** (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2) indexed in an in-memory ChromaDB collection with `hnsw:space="cosine"` and `all-MiniLM-L6-v2` embeddings.
* **Retrieval Evaluation (16 questions in `policy_eval.csv`):**
  * **Answerable (12 questions):** Top-3 file hit rate = **12 / 12**, Top-1 file accuracy = **12 / 12**, Top-1 cosine similarity range = **0.334 to 0.637** (mean **0.51**).
  * **Unanswerable (4 questions):** Top-1 cosine similarities = **0.069, −0.047, 0.295, 0.304**.
  * **Keyword Overlap Baseline:** Top-1 accuracy = **9 / 12** (misses paraphrased queries such as *"top-up money"* or *"cheaper pack"*). Semantic embeddings outperform keyword matching because dense vectors map synonyms and paraphrases (*"top-up"* ↔ *"recharge"*, *"breaking up"* ↔ *"pixelation"*) to nearby regions in embedding space. Among unanswerable questions, *"Is international roaming available on the mobile app?"* comes closest to the answerable range (**0.304**) because terms like *"app"* and *"available"* overlap lexically and semantically with Tata Play's app support and channel policies.
* **Calibration, Grounding & Chunk-Size Comparison:**
  * Setting the rejection threshold at **0.320** (midpoint between 0.304 and 0.334) yields **12 / 12** grounded answers containing the expected fact and **4 / 4** unanswerable questions receiving the exact fallback `"I don't have enough information to answer that."` (whereas the ungrounded prompt hallucinates the same invented 3-day / INR 500 response for all 16 questions). However, the decision margin between 0.304 and 0.334 is only **0.030**, meaning minor embedding model updates could flip borderline out-of-scope queries.
  * Rebuilding with smaller chunks (`size=200, overlap=30`) produces **25 chunks**, lowering top-3 fact recall to **11 / 12** and grounded answer accuracy to **8 / 12** because aggressive splitting severs conditional clauses from their surrounding policy rules and timelines.

### Task 5 — End-to-End Retention Copilot (`copilot.py` & `outputs/retention_briefs.jsonl`)

* **Execution Summary (15 Priority Subscribers):**
  * **Valid & consistent briefs:** **15 / 15** (all passed `RetentionBrief` Pydantic validation, SQLite re-scoring assertion within `1e-4`, ID/band consistency checks, and cited `retention_offers_policy.txt`).
  * **Risk Band Distribution:** **13 High**, **2 Medium**, **0 Low**.
  * **Action Distribution:** **4** auto-renew setup call + 7-day grace extension, **4** 15% loyalty discount for 3 recharges, **5** free add-on pack for 2 months, and **2** no retention offer (`Medium` risk).
* **Verified Policy Decision Table (`retention_offers_policy.txt`):**
  | Risk Band | Condition | Prescribed Retention Action | Policy Source |
  | :--- | :--- | :--- | :--- |
  | **High** | `failed_recharges_6m >= 3` | Auto-renew setup call and 7-day grace extension | `retention_offers_policy.txt` |
  | **High** | `failed_recharges_6m < 3` and `tenure_months >= 12` | 15% loyalty discount on next three recharges | `retention_offers_policy.txt` |
  | **High** | `failed_recharges_6m < 3` and `tenure_months < 12` | Free add-on pack for 2 months | `retention_offers_policy.txt` |
  | **Medium / Low** | All subscribers below `0.40` churn probability | No retention offer applies; continue monitoring | `retention_offers_policy.txt` |

---

## Limitations and Next Steps

1. **Synthetic Data Generation:** All subscriber records, recharge logs, tickets, and policy rules are generated deterministically from synthetic distributions; production deployment requires retraining on historical billing logs with real seasonal churn patterns and payment gateway failure codes.
2. **Single Observation Window:** Models are trained on a single snapshot ending `2026-03-31` to predict April 2026 churn; implementing rolling out-of-time backtests across multiple months is needed to verify temporal stability against concept drift.
3. **Offline Deterministic Mock LLM:** All classification, extraction, and RAG evaluations use `mock_llm.py` rather than a live foundation model; before production rollout, prompts and retry parsers should be benchmarked against live LLMs (`LLM_MODE=live`) to handle richer linguistic variability and adversarial inputs.
4. **Retrospective Priority List Evaluation:** The top-15 revenue-at-risk list in Part C is evaluated on held-out test subscribers whose April 2026 churn outcomes were already recorded; true business lift must be validated via a randomized A/B holdout experiment on active subscribers.
5. **Narrow RAG Rejection Margin:** The cosine similarity gap between the lowest answerable policy question (0.334) and highest unanswerable question (0.304) is only 0.030; adding a cross-encoder reranker and expanding negative out-of-scope calibration queries would make abstention more robust.
