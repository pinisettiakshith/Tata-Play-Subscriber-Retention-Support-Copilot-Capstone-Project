# Tata-Play-Subscriber-Retention-Support-Copilot-Capstone-Project
# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an internal data, machine learning, and language-model pipeline built across four connected parts to support retention and customer experience operations:
1. **Part A — Data Foundation:** Audits raw subscriber and recharge CSV exports, standardizes text and numeric fields without imputing missing values prematurely, persists clean tables to SQLite (`data/tataplay.db`), and executes analytical SQL queries (`sql/queries.sql`).
2. **Part B — Churn Prediction:** Engineers point-in-time recharge features as of `2026-03-31`, demonstrates and removes target-window leakage, fits leak-free preprocessing pipelines (`ColumnTransformer`) strictly on training rows, tunes `LogisticRegression` and `RandomForestClassifier` with 5-fold stratified cross-validation, selects alert thresholds using asymmetric business misclassification costs (INR 1,200 missed churner vs. INR 300 needless offer), and exports `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
3. **Part C — Segmentation & Revenue at Risk:** Segments subscribers with K-means clustering (`outputs/segments.csv`), evaluates viewing-metric collinearity, fits `LinearRegression`, `Ridge`, and `Lasso` spend predictors on active subscribers, and ranks held-out test subscribers by expected revenue at risk (`outputs/retention_priority.csv`).
4. **Part D — Support Copilot:** Builds a retry-capable chat API client (`llm_client.py`) supporting `mock_llm.py` and an optional live endpoint switch, compares weak/zero-shot/few-shot ticket classifiers (`outputs/ticket_classification.csv`), validates structured ticket extraction with Pydantic and self-correction retries (`outputs/ticket_extractions.jsonl`), evaluates a cosine-similarity ChromaDB policy RAG pipeline (`outputs/rag_eval.csv`), and generates validated retention briefs (`copilot.py` -> `outputs/retention_briefs.jsonl`).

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

*(Tested on Python 3.11 with `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`, and `joblib==1.6.0`.)*

---

## Part A

### Raw Table Audit (`subscribers.csv` & `recharges.csv`)

* **`subscribers.csv`:** Shape `(2415, 17)`; column types include integers (`tenure_months`, `add_on_count`, `monthly_recharge_inr`, `channels_watched`, `support_calls_90d`, `churned`), floats (`age`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `next_cycle_recharge_inr`), and strings (`subscriber_id`, `city`, `plan_id`, `payment_mode`, `auto_renew`, `closure_request_logged`).
  * Missing values: `age` has **99** missing (**4.10%**), `payment_mode` has **116** missing (**4.80%**), and `next_cycle_recharge_inr` has **516** missing (**21.37%**); all other 14 columns have **0** missing (**0.00%**).
  * Key audit counts: **2,415** rows, **15** exact duplicate rows, **2,400** distinct `subscriber_id`, **99** blank `age`, **6** `age` values outside 10–100, **116** blank `payment_mode`, **22** distinct raw `city` spellings, **6** distinct raw `auto_renew` spellings, and **516** blank `next_cycle_recharge_inr`.
* **`recharges.csv`:** Shape `(13055, 6)`; all 6 columns (`recharge_id`, `subscriber_id`, `recharge_date`, `amount_inr`, `status`, `channel`) load initially as strings (`object`/`str`) with **0** raw missing values (**0.00%**).
  * Key audit counts: **13,055** rows, **60** exact duplicate rows, **12,995** distinct `recharge_id`, **366** `amount_inr` values that are not plain numbers, **6** distinct raw `status` spellings, and **10** orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

### Cleaning Rules & No-Imputation Policy

No missing values were filled in Part A because imputation parameters (such as median age or most-frequent payment mode) must be learned exclusively from the training split in Part B so that validation and test rows cannot leak distributional information into training transformations.

| Table | Rule Applied | Values / Rows Changed | Post-Cleaning State |
| :--- | :--- | :--- | :--- |
| `subscribers` | Remove exact duplicate rows | 15 rows dropped | **2,400** unique subscribers remain |
| `subscribers` | Trim whitespace, ignore case, and map city variants (`Bangalore`→`Bengaluru`, `Bombay`→`Mumbai`, `Madras`→`Chennai`, `Calcutta`→`Kolkata`, `New Delhi`→`Delhi`, `Hyd`→`Hyderabad`) | 907 raw strings normalized | Mumbai **524**, Delhi **436**, Chennai **391**, Bengaluru **386**, Hyderabad **262**, Pune **245**, Kolkata **156** |
| `subscribers` | Standardize `auto_renew` (`Y`/`yes`→`Yes`, `N`/`no`→`No`) | 720 raw strings normalized | `No`: **1,355** / `Yes`: **1,045** |
| `subscribers` | Replace `age` values outside 10–100 with `NaN` | 6 invalid ages nulled | **104** missing `age` and **114** missing `payment_mode` remain; **514** churned (**21.42%**) |
| `recharges` | Remove exact duplicate rows and orphan `subscriber_id` rows | 60 duplicates + 10 orphans dropped | **12,985** valid recharge rows remain |
| `recharges` | Lower-case `status` | 2,908 mixed-case strings standardized | `success`: **11,442**, `failed`: **1,422**, `pending`: **121** |
| `recharges` | Convert `amount_inr` to numeric; rebuild non-numeric strings from subscriber `monthly_recharge_inr` and format `recharge_date` as `YYYY-MM-DD` | **364** `amount_inr` values rebuilt | Total successful recharge amount: **INR 6,457,573** |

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
  *(Verified with a pandas `groupby` on successful recharges: Premium sum = 1,471,199, mean = 860.35, distinct subscribers = 339.)*

* **Q2 — Subscribers Who Never Successfully Recharged:**
  * **76 subscribers** have zero successful recharges, of whom **68 have `tenure_months = 0`**.
  * An `INNER JOIN` only keeps rows where a matching `subscriber_id` exists in both tables, so subscribers without any successful recharge row have no match and are silently excluded. A `LEFT JOIN` keeps every row from `subscribers` and exposes accounts lacking successful recharges via `NULL` recharge columns.

* **Q3 — Ranking Within a City:**
  * Subscribers with `RANK() = 1` per city: **Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4** (while `ROW_NUMBER() = 1` returns **1** subscriber per city).
  * Kolkata's first four rows:
    * `TP00074`: **6,876** (`RANK` = 1, `DENSE_RANK` = 1, `ROW_NUMBER` = 1)
    * `TP00917`: **6,876** (`RANK` = 1, `DENSE_RANK` = 1, `ROW_NUMBER` = 2)
    * `TP00143`: **6,582** (`RANK` = 3, `DENSE_RANK` = 2, `ROW_NUMBER` = 3)
    * `TP01355`: **6,582** (`RANK` = 3, `DENSE_RANK` = 2, `ROW_NUMBER` = 4)
  * To find "the top spender per city" (preserving ties for first place), use `RANK()` (or `DENSE_RANK()`, which gives the identical `= 1` set) because `ROW_NUMBER()` arbitrarily breaks ties and omits co-leaders, whereas `DENSE_RANK()` differs from `RANK()` only in numbering ranks after a tie.

* **Q4 — Running Total for Subscriber `TP00010`:**
  * **5 successful recharge rows**, with `running_total_inr` ending at **2,490**.

---

## Part B

### Problem Framing & Split

| Question | Answer |
| :--- | :--- |
| **What decision does the prediction drive?** | Whether to intervene proactively with a retention offer prior to the April 2026 billing cycle. |
| **Who acts and what do they do differently?** | The Retention Desk contacts flagged subscribers with targeted policy offers (auto-renew setup + grace period, 15% loyalty discount, or free add-on pack) instead of taking no outreach action. |
| **What is the exact target column?** | `churned` (`1` = cancelled in April 2026, `0` = retained). |
| **Is the target a number, a category, or absent?** | Binary category (`0` or `1`). |
| **What does a wrong prediction cost?** | Missing a churner (False Negative) costs **INR 1,200** in lost revenue; offering a retention deal to a subscriber who would have stayed (False Positive) costs **INR 300**. |

* **Class Balance & Feature Check:** **514 of 2,400 subscribers churned (21.42%)**; `recency_days` is missing for **76 subscribers** who had no successful recharges on or before `2026-03-31`.
* **Three-Way Split:** Stratified splitting yields **1,440 training rows (308 churners)**, **480 validation rows (103 churners)**, and **480 test rows (103 churners)**. The training set fits model weights and preprocessing statistics, the validation set compares candidate models and selects the cost-optimal threshold, and the test set is touched only once at the very end for unbiased final evaluation.

### Data Leakage & Preprocessing

* **Columns Excluded for Leakage:** `closure_request_logged` (logged while a subscriber is actively leaving during the April label window) and `next_cycle_recharge_inr` (known only after the next billing cycle completes).
* **Leakage Experiment (Validation Set):**
  * **With leakage columns:** Accuracy = **0.983**, Churn F1 = **0.961**
  * **Without leakage columns:** Accuracy = **0.821**, Churn F1 = **0.514**
  * The leaky model cannot be shipped because its near-perfect F1 depends on closure logs and next-cycle payment outcomes recorded during or after churn occurs. At prediction time (`2026-03-31`), neither field exists, so the deployed model would lack its primary signals.
* **Leak-Free `ColumnTransformer` (Fit on Training Rows Only):**
  * Output columns after one-hot encoding: **31 columns** (confirmed **0** remaining `NaN` values after transformation).
  * Learned median `age` (training set): **38.0**.
  * Scaler mean `tenure_months` (training set): **22.65** versus full-data mean **22.46** (they differ because the scaler is fit solely on the 1,440 training rows rather than all 2,400 rows to avoid leaking validation/test distribution statistics).

### Baselines, Overfitting Depth Sweep & Cross-Validation

* **Validation Set Baselines & Untuned Models:**
  * Majority-class baseline (always "stays"): Accuracy = **0.785**, Churn F1 = **0.000**.
  * `LogisticRegression(max_iter=1000)` pipeline: Accuracy = **0.833**, Precision = **0.646**, Recall = **0.495**, Churn F1 = **0.560**.
  * Unrestricted `DecisionTreeClassifier(random_state=42)`: Training Accuracy = **1.000**, Validation F1 = **0.462**.
  * Default `RandomForestClassifier(n_estimators=100, random_state=42)`: Training Accuracy = **1.000**, Validation F1 = **0.514**.
* **Decision Tree `max_depth` Sweep (1 to 10):**
  | `max_depth` | Training Accuracy | Validation Churn F1 |
  | :---: | :---: | :---: |
  | 1 | 0.815 | 0.258 |
  | 2 | 0.819 | 0.378 |
  | 3 | 0.838 | 0.449 |
  | 4 | 0.848 | 0.479 |
  | 5 | 0.862 | 0.512 |
  | 6 | 0.880 | 0.545 |
  | 7 | 0.901 | 0.516 |
  | 8 | 0.922 | 0.495 |
  | 9 | 0.941 | 0.468 |
  | 10 | 0.957 | 0.440 |
  * The widening gap between rising training accuracy (0.815 to 0.957) and falling validation F1 after depth 6 (0.545 down to 0.440) demonstrates classic overfitting. Because a greedy decision tree splits each node on the locally best feature threshold without global pruning, deeper splits isolate small, noisy pockets of training observations that fail to generalize.
* **5-Fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring="f1"`):**
  * Random Forest grid size: **45** hyperparameter combinations (`3 × 5 × 3`), resulting in **225** model fits across 5 folds (Logistic Regression evaluated **5** combinations / **25** fits).
  * **Logistic Regression:** Best `clf__C = 100`, Mean CV F1 = **0.507** (std **0.035**).
  * **Random Forest:** Best `clf__max_depth = 8, clf__max_features = 5, clf__n_estimators = 100`, Mean CV F1 = **0.434** (std **0.060**).
  * Logistic Regression is more consistent across folds (standard deviation **0.035** vs. **0.060**), which matters because lower variance across data splits indicates more predictable generalization when deployed on future monthly subscriber cohorts.

### Cost-Based Threshold Selection & Final Test Evaluation

* **Validation Cost Search (`0.10` to `0.90` in steps of `0.05`):**
  * **Random Forest:** Cheapest validation threshold = **0.30**, Validation Cost = **INR 51,900**.
  * **Logistic Regression:** Cheapest validation threshold = **0.20**, Validation Cost = **INR 56,400**.
* **Single Test-Set Evaluation (480 subscribers, 103 churners):**
  | Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
  | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | No Action Policy | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
  | Offer Everybody Policy | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
  | **Random Forest (Selected)** | **0.30** | **311** | **66** | **29** | **74** | **0.529** | **0.718** | **0.609** | **54,600** |
  | Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
* **Model Selection Justification:** Selected **Random Forest (`max_depth=8, max_features=5, n_estimators=100`, threshold `0.30`)** based strictly on its lower validation cost (**INR 51,900** vs. **INR 56,400**). On the held-out test set, it achieves a cost of **INR 54,600** (**44.2%** of the INR 123,600 no-action cost, well below the 60% ceiling of INR 74,160), **0.718 recall** (bar ≥ 0.55), and **0.609 F1** (bar ≥ 0.50). Although Logistic Regression offers straightforward linear log-odds coefficients for stakeholder explanation, Random Forest captures non-linear feature interactions (such as high support calls paired with disabled auto-renew) with substantially higher precision (0.529 vs. 0.457), avoiding 36 unnecessary retention calls on the test set while remaining transparent via global feature importances.

### Explainability, Persistence & Leakage Verification

* **Top 5 Random Forest Features (`get_feature_names_out()`):**
  1. `num__support_calls_90d` (**0.203**): Frequent recent support calls are the strongest driver of churn risk.
  2. `num__recency_days` (**0.091**): Longer elapsed time since the last successful recharge signals payment disengagement.
  3. `num__tenure_months` (**0.084**): Newer subscribers churn at substantially higher rates than long-tenure customers.
  4. `cat__auto_renew_No` (**0.078**): Manual renewal friction increases monthly cancellation risk.
  5. `num__hours_watched_per_week` (**0.067**): Lower weekly viewing hours indicate weaker product attachment.
* **Logistic Regression Coefficient Signs:**
  * `num__support_calls_90d`: **+1.07** (positive — more support calls increase predicted churn odds).
  * `num__tenure_months`: **−0.51** (negative — longer tenure lowers predicted churn odds).
  * `num__n_failed_6m`: **+0.21** (positive — failed recharge attempts increase predicted churn odds).
* **Persistence & Zero-Leakage Guarantee:** Saved the selected pipeline to `outputs/churn_model.joblib`, verified exact probability reproduction after `joblib.load`, and exported 480 test predictions to `outputs/test_scores.csv`. **No imputer, scaler, encoder, or threshold search ever saw test rows.** Datasets were used in strict sequence: (1) stratified 60/20/20 split, (2) preprocessing and 5-fold `GridSearchCV` fit exclusively on `train` (1,440 rows), (3) threshold optimization and model selection exclusively on `val` (480 rows), and (4) single final scoring on `test` (480 rows).

---

## Part C

### K-Means Clustering & Segment Profiles

| K | Inertia | Silhouette Score |
| :---: | ---: | :---: |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| **4** | **2193.9** | **0.340** |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

* **Why K = 4 Was Chosen:** Adding clusters from $K=2$ to $K=8$ always lowers inertia because more centroids shrink within-cluster Euclidean distances (reaching zero when $K=N$). Meanwhile, $K=2$ yields the highest silhouette score (0.420) merely by bisecting the base into two broad halves, which is too coarse for differentiated marketing. Neither metric alone picks $K$; choosing **$K=4$** captures the primary elbow bend in inertia while separating four distinct, actionable behavioral groups.
* **Segment Profiles (`K = 4`, note that raw cluster numbers are unordered labels):**
  | Segment Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
  | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
  | **Premium** | 480 | 35.1 | 33.8 | 942.10 | 11.0% | Priority technician dispatch & VIP loyalty rewards |
  | **At-Risk** | 784 | 6.3 | 13.5 | 448.20 | 33.2% | Early onboarding check-ins & auto-renew activation offers |
  | **Loyal Standard** | 593 | 34.4 | 20.9 | 501.40 | 14.8% | Targeted HD or sports add-on upsell campaigns |
  | **Budget Light** | 543 | 20.8 | 7.2 | 275.60 | 23.0% | Low-cost regional pack retention offers |
* **Hand-Calculated New Subscriber Assignment (`tenure=4`, `hours=15`, `recharge=520`):** Standardizing with the fitted `StandardScaler` and computing Euclidean distances to each centroid assigns the subscriber to the **At-Risk** segment at distance **0.15** (next nearest centroid at distance **1.71**), matching `kmeans.predict` exactly.

### Collinearity & Regularized Spend Regression

* **Viewing-Feature Correlation Matrix & Pairs with $|r| > 0.90$:**
  | Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
  | :--- | :---: | :---: | :---: | :---: |
  | `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
  | `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
  | `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
  | `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |
  * Five pairs exceed $|r| > 0.90$: **hours–HD (0.979)**, **hours–sports (0.947)**, **hours–channels (0.938)**, **HD–sports (0.927)**, and **HD–channels (0.921)** (`sports–channels` at 0.891 is below the threshold).
* **Spend Model Results (`churned = 0`: 1,508 train / 378 test rows):**
  | Model | Best Alpha | CV $R^2$ | Test $R^2$ | Test MAE (INR) | Test RMSE (INR) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | Linear Regression | — | — | 0.993 | 19.85 | 24.92 |
  | Ridge | 0.01 | 0.993 | 0.993 | 19.85 | 24.92 |
  | Lasso (`max_iter=10000`) | 0.10 | 0.993 | 0.993 | 19.84 | 24.91 |
* **Lasso Zero Coefficients & Coefficient Stability:**
  * Lasso (`alpha = 0.1`) sets **`tenure_months`**, **`hours_watched_per_week`**, and **`channels_watched`** to **exact zero**. Because `hours_watched_per_week` and `channels_watched` are over 92% correlated with `hd_hours_per_week` and `sports_hours_per_week` (which directly determine next-cycle spend), Lasso's $L_1$ penalty zeroes out the redundant correlated predictors without hurting predictive accuracy.
  * Across five 80% subsamples of the training set, the population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient is **1.95** for Linear Regression versus **0.90** for `Ridge(alpha=30)`. This shows that individual unregularized regression weights should not be interpreted as stable feature effects when predictors are collinear, because slight data variations cause large offsetting swings among correlated coefficients.

### Revenue at Risk Priority List (`outputs/retention_priority.csv`)

* For the 480 test subscribers, multiplying `churn_probability` by Ridge-predicted `predicted_next_recharge_inr` yields a top-15 list with a combined revenue at risk of **INR 11,482.50**, of whom **12 of 15 (80.0%) actually churned** (exceeding the ≥ 9 bar and nearly 4× the 21.4% base rate).
* Because this priority list is constructed from held-out test-set subscribers whose April 2026 churn outcomes are already known, it illustrates the ranking methodology retrospectively rather than serving as a live forward-looking evaluation.

---

## Part D

### Task 1 — Resilient Chat API Client (`llm_client.py`)

* **Live Endpoint Configuration:** Setting `LLM_MODE=live` and `OPENROUTER_API_KEY=<key>` in `.env` (excluded via `.gitignore`) switches `call_llm` from `mock_llm.post` to `requests.post` against the live OpenRouter endpoint by configuration alone without modifying client code.
* **Client Demonstrations (`mock_llm.reset()` called before each):**
  * **(a) Non-retryable client errors:** Omitting the `Authorization` header raises `LLMAPIError` with HTTP **401**, and calling a wrong URL raises `LLMAPIError` with HTTP **404** immediately without retrying.
  * **(b) Length truncation:** Setting `max_tokens=3` returns `finish_reason="length"` and logs a truncation warning.
  * **(c) Statelessness:** Sending `"What is my name?"` alone returns `"I do not know your name."`, while including the earlier turn `"My name is Asha."` and assistant reply in `messages` returns `"Your name is Asha."`.
  * **(d) Rate-limit backoff recovery:** Running 30 calls in a loop triggers exactly **3** HTTP 429 rate limits (on calls 9, 18, and 27), all recovered via exponential backoff (`0.05s × 2^n`), completing in **33** total `post()` calls.

### Task 2 — Prompt Design & Few-Shot Ticket Classification (`outputs/ticket_classification.csv`)

| Prompt Variant | Valid Labels (of 146) | Correct Predictions | Accuracy | Recovered 429s |
| :--- | :---: | :---: | :---: | :---: |
| Weak Prompt | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong Zero-Shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| **Few-Shot (13 examples)** | **146 / 146** | **142 / 146** | **97.26%** | **18** |

* **Analysis of the 4 Remaining Few-Shot Errors:** Every ticket misclassified by the few-shot prompt mentions **two intents** in the same message (for example, requesting cancellation due to picture freezing, or stating *"I do not want to cancel, but there is no signal"*). Adding explicit intent-precedence instructions to the system prompt (e.g., prioritizing explicit cancellation/plan-change requests over background technical symptoms and ignoring negated intents) alongside multi-intent contrast examples in the few-shot block would resolve these errors.
* **Chain-of-Thought (CoT) Prompting:** CoT prompting is worth its extra token cost on multi-step reasoning tasks—such as complex policy eligibility rules or arithmetic calculations—where intermediate deductions prevent logic errors, but it is unnecessary here because single-ticket routing is a direct intent-matching task where extra reasoning tokens add latency and cost without improving accuracy.

### Task 3 — Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)

* **Pydantic `TicketRecord` Demonstration:**
  * `urgency="3"` is coerced cleanly to integer `3` (`int`).
  * `urgency=9` raises `ValidationError` on field `('urgency',)` with error type `less_than_equal`.
  * `category="refund"` raises `ValidationError` on field `('category',)` with error type `literal_error`.
* **150-Ticket Extraction Run Outcomes:**
  * **Valid on first attempt:** **118** | **Valid after one retry:** **28** | **Routed to `manual_review`:** **4** (the four `"..."` tickets).
  * **First-attempt failures (32 total):** **16 non-JSON replies** (12 wrapped in conversational prose + 4 unreadable tickets) and **16 valid JSON replies breaking schema rules** (6 with `urgency=7` and 10 with `category="Billing Issue"`).
  * **Recovered rate limits:** **23** | **Among 146 valid records:** **31** have `wants_refund=True` and **75** have a `null` `subscriber_id`.
  * **Production workflow:** In production, `manual_review` tickets are routed to a human support triage queue with the raw message and validation error trace, while valid records with `subscriber_id=null` are enriched via CRM caller-ID or account lookup before creating a case.

### Task 4 — Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)

* **Chunking & Vector Store (`size=400, overlap=60`):** Produces **13 chunks** (`cancellation_policy.txt`: **2**, `plan_change_policy.txt`: **3**, `recharge_and_refund_policy.txt`: **3**, `retention_offers_policy.txt`: **3**, `technical_support_policy.txt`: **2**) stored in an in-memory ChromaDB collection configured with `hnsw:space="cosine"` and `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` (with `ONNXMiniLM_L6_V2` fallback).
* **Retrieval Evaluation (16 questions in `policy_eval.csv`):**
  * **Answerable (12 questions):** Top-3 file hits = **12 / 12**, Top-1 file accuracy = **12 / 12**, Top-1 cosine similarity range = **0.334 to 0.637** (mean **0.51**).
  * **Unanswerable (4 questions):** Top-1 similarities = **0.069, −0.047, 0.295, 0.304**.
  * **Keyword Overlap Baseline:** Top-1 accuracy = **9 / 12**. Semantic retrieval outperforms keyword matching because dense embeddings capture paraphrases and synonyms (such as *"top-up"* ↔ *"recharge"* and *"breaking up"* ↔ *"pixelation"*) that share no exact stems. Among the four unanswerable questions, *"Is international roaming available on the mobile app?"* comes closest (**0.304**) to the answerable range because words like *"app"* and *"available"* overlap semantically with Tata Play's app support and channel availability policies.
* **Calibration, Grounding & Chunk-Size Trade-Off:**
  * Choosing a rejection threshold of **0.320** (midpoint between 0.304 and 0.334) yields **12 / 12** grounded answers containing the expected fact and **4 / 4** unanswerable questions receiving the exact fallback `"I don't have enough information to answer that."` (whereas the ungrounded prompt outputs the same confident invented answer for all 16 questions). However, the margin between the two ranges is only **0.030** wide, meaning slight embedding differences across builds can flip borderline queries.
  * Rebuilding with smaller chunks (`size=200, overlap=30`) produces **25 chunks**, reducing top-3 fact recall to **11 / 12** and grounded answer accuracy to **8 / 12** because overly short windows split conditional policy clauses from their associated timeframes and fees.

### Task 5 — Retention Copilot (`copilot.py` -> `outputs/retention_briefs.jsonl`)

* **Execution Summary (15 Priority Subscribers):**
  * **Valid & consistent briefs:** **15 / 15** (all validated by `RetentionBrief`, verified against `churn_model.joblib` within `1e-4`, passed consistency checks, and cited `retention_offers_policy.txt`).
  * **Counts by `risk_band`:** **13 High**, **2 Medium**, **0 Low**.
  * **Counts by `recommended_action`:** **4** auto-renew setup call + 7-day grace extension, **4** 15% loyalty discount on next three recharges, **5** free add-on pack for 2 months, and **2** `"No retention offer applies; keep monitoring the account."`.
* **Verified Policy Decision Rules (`retention_offers_policy.txt`):**
  | Risk Band | Subscriber Condition | Recommended Action | Policy Source |
  | :--- | :--- | :--- | :--- |
  | **High** | `failed_recharges_6m >= 3` | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
  | **High** | `failed_recharges_6m < 3` and `tenure_months >= 12` | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
  | **High** | `failed_recharges_6m < 3` and `tenure_months < 12` | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
  | **Medium / Low** | Churn probability `< 0.40` | No retention offer applies; keep monitoring the account. | `retention_offers_policy.txt` |

---

## Limitations and Next Steps

1. **Synthetic Data Distributions:** All subscribers, recharges, support tickets, and policy texts are generated synthetically; real-world deployment requires retraining on historical production billing and CRM records that reflect seasonal viewing shifts and payment-gateway outages.
2. **Single Static Observation Window:** Models are fit on a single snapshot ending `2026-03-31` to predict April 2026 churn; implementing rolling multi-month out-of-time validation is necessary to guard against temporal concept drift.
3. **Deterministic Offline Mock LLM:** All language-model experiments run against `mock_llm.py` rather than a live foundation model; benchmarking prompts, retry loops, and JSON parsers against live endpoints (`LLM_MODE=live`) is needed to handle open-ended phrasing and prompt-injection edge cases.
4. **Retrospective Priority List Evaluation:** The top-15 revenue-at-risk ranking in Part C is evaluated on test-set subscribers whose April 2026 outcomes are already recorded; measuring true incremental retention lift requires a randomized A/B holdout trial on active subscribers.
5. **Thin RAG Rejection Margin:** The cosine similarity gap between the lowest answerable question (0.334) and highest unanswerable question (0.304) is only 0.030; adding a cross-encoder reranker and a broader negative calibration set would improve abstention reliability.
