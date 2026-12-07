"""Part B: Leak-free churn modeling, cross-validation, cost-based thresholding, and test evaluation."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
COST_FN = 1200  # missed churner
COST_FP = 300   # needless retention offer


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    """Compute business cost: 1200 * FN + 300 * FP."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(COST_FN * fn + COST_FP * fp)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    df = build_features(subs, rech)
    print("=== PART B: TASK 1 & 2 - FRAMING, FEATURES & SPLIT ===")
    print(f"  Class balance: {int(df['churned'].sum())} of {len(df)} ({df['churned'].mean() * 100:.2f}%)")
    print(f"  Missing recency_days count: {int(df['recency_days'].isna().sum())}")

    # Three-way stratified split: 60% train (1440), 20% val (480), 20% test (480)
    y = df["churned"].values
    idx_all = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(idx_all, test_size=0.20, stratify=y, random_state=42)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.25, stratify=y[idx_trainval], random_state=42
    )

    train_df = df.iloc[idx_train].copy()
    val_df = df.iloc[idx_val].copy()
    test_df = df.iloc[idx_test].copy()

    print(
        f"  Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | "
        f"Churners: {int(train_df['churned'].sum())} / {int(val_df['churned'].sum())} / {int(test_df['churned'].sum())}"
    )

    # Task 2(c): Leakage experiment
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_pipe = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_pipe.fit(train_df[leaky_num + leaky_cat], train_df["churned"])
    leaky_pred = leaky_pipe.predict(val_df[leaky_num + leaky_cat])

    clean_rf_pipe = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_pipe.fit(train_df[ALL_FEATURES], train_df["churned"])
    clean_rf_pred = clean_rf_pipe.predict(val_df[ALL_FEATURES])

    print("\nLeakage Experiment (Validation Set):")
    print(
        f"  WITH leakage    -> Accuracy: {accuracy_score(val_df['churned'], leaky_pred):.3f}, "
        f"Churn F1: {f1_score(val_df['churned'], leaky_pred):.3f}"
    )
    print(
        f"  WITHOUT leakage -> Accuracy: {accuracy_score(val_df['churned'], clean_rf_pred):.3f}, "
        f"Churn F1: {f1_score(val_df['churned'], clean_rf_pred):.3f}"
    )

    # -----------------------------------------------------------------------
    # Task 3: Preprocess without leakage
    # -----------------------------------------------------------------------
    print("\n=== PART B: TASK 3 - LEAK-FREE PREPROCESSING ===")
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_trans = prep.fit_transform(train_df[ALL_FEATURES])
    X_val_trans = prep.transform(val_df[ALL_FEATURES])

    age_idx = NUMERIC_FEATURES.index("age")
    ten_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_age_median = prep.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    learned_tenure_mean = prep.named_transformers_["num"].named_steps["scaler"].mean_[ten_idx]
    full_tenure_mean = df["tenure_months"].mean()

    assert not np.isnan(X_train_trans).any() and not np.isnan(X_val_trans).any()
    print(f"  Output columns: {X_train_trans.shape[1]} | NaNs remaining: 0")
    print(f"  Learned median age (train): {learned_age_median:.1f}")
    print(f"  Scaler mean tenure (train): {learned_tenure_mean:.2f} vs Full-data mean tenure: {full_tenure_mean:.2f}")

    # -----------------------------------------------------------------------
    # Task 4: Baseline, Simple Models, and Overfitting Depth Sweep
    # -----------------------------------------------------------------------
    print("\n=== PART B: TASK 4 - BASELINES & DEPTH SWEEP ===")
    y_train = train_df["churned"].values
    y_val = val_df["churned"].values

    maj_pred = np.zeros_like(y_val)
    print(f"  Majority baseline -> Accuracy: {accuracy_score(y_val, maj_pred):.3f}, F1: {f1_score(y_val, maj_pred):.3f}")

    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(train_df[ALL_FEATURES], y_train)
    lr_val_pred = lr_base.predict(val_df[ALL_FEATURES])
    print(
        f"  Default LogReg    -> Acc: {accuracy_score(y_val, lr_val_pred):.3f} | "
        f"Prec: {precision_score(y_val, lr_val_pred):.3f} | "
        f"Rec: {recall_score(y_val, lr_val_pred):.3f} | "
        f"F1: {f1_score(y_val, lr_val_pred):.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(train_df[ALL_FEATURES], y_train)
    print(
        f"  Unrestricted DT   -> Train Acc: {accuracy_score(y_train, dt_unres.predict(train_df[ALL_FEATURES])):.3f}, "
        f"Val F1: {f1_score(y_val, dt_unres.predict(val_df[ALL_FEATURES])):.3f}"
    )
    print(
        f"  Default RF (100)  -> Train Acc: {accuracy_score(y_train, clean_rf_pipe.predict(train_df[ALL_FEATURES])):.3f}, "
        f"Val F1: {f1_score(y_val, clean_rf_pred):.3f}"
    )

    print("\n  Decision Tree Depth Sweep (1..10):")
    print("  Depth | Train Acc | Val F1")
    for d in range(1, 11):
        dt_d = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt_d.fit(train_df[ALL_FEATURES], y_train)
        tr_acc = accuracy_score(y_train, dt_d.predict(train_df[ALL_FEATURES]))
        va_f1 = f1_score(y_val, dt_d.predict(val_df[ALL_FEATURES]))
        print(f"  {d:5d} | {tr_acc:9.3f} | {va_f1:6.3f}")

    # -----------------------------------------------------------------------
    # Task 5: Tune with 5-Fold Stratified Cross-Validation
    # -----------------------------------------------------------------------
    print("\n=== PART B: TASK 5 - GRIDSEARCHCV (5-FOLD STRATIFIED) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
    )
    lr_grid.fit(train_df[ALL_FEATURES], y_train)

    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        cv=cv,
        scoring="f1",
    )
    rf_grid.fit(train_df[ALL_FEATURES], y_train)

    lr_std = lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
    rf_std = rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]
    print(f"  RF Grid combinations: {len(rf_grid.cv_results_['params'])} -> Total fits: {len(rf_grid.cv_results_['params']) * 5}")
    print(f"  Best LogReg: {lr_grid.best_params_} | CV F1: {lr_grid.best_score_:.3f} (std {lr_std:.3f})")
    print(f"  Best RF:     {rf_grid.best_params_} | CV F1: {rf_grid.best_score_:.3f} (std {rf_std:.3f})")

    # -----------------------------------------------------------------------
    # Task 6: Cost-Based Threshold Selection on Validation, Single Test Eval
    # -----------------------------------------------------------------------
    print("\n=== PART B: TASK 6 - THRESHOLD OPTIMIZATION & TEST EVALUATION ===")
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

    best_models = {"RandomForest": rf_grid.best_estimator_, "LogisticRegression": lr_grid.best_estimator_}
    chosen_thresh = {}
    val_costs = {}

    for name, est in best_models.items():
        val_probs = est.predict_proba(val_df[ALL_FEATURES])[:, 1]
        best_t, best_c = 0.50, float("inf")
        for t in thresholds:
            preds = (val_probs >= t).astype(int)
            c = expected_cost(y_val, preds)
            if c < best_c:
                best_c = c
                best_t = float(t)
        chosen_thresh[name] = best_t
        val_costs[name] = best_c
        print(f"  {name:18s} -> Optimal Val Threshold: {best_t:.2f} | Val Cost: INR {best_c:,}")

    y_test = test_df["churned"].values
    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (len(y_test) - y_test.sum()))
    print(f"\n  Test Reference Policies -> No action: INR {no_action_cost:,} | Offer everybody: INR {offer_all_cost:,}")

    for name, est in best_models.items():
        t = chosen_thresh[name]
        test_probs = est.predict_proba(test_df[ALL_FEATURES])[:, 1]
        test_preds = (test_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
        cost = expected_cost(y_test, test_preds)
        print(
            f"  {name:18s} (t={t:.2f}) -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
            f"Prec={precision_score(y_test, test_preds):.3f}, Rec={recall_score(y_test, test_preds):.3f}, "
            f"F1={f1_score(y_test, test_preds):.3f} | Test Cost=INR {cost:,}"
        )

    # Select model with lower validation cost
    selected_name = min(val_costs, key=val_costs.get)
    selected_model = best_models[selected_name]
    print(f"\n  Selected Model (by validation cost): {selected_name}")

    # -----------------------------------------------------------------------
    # Task 7: Explain, Persist & Export Test Scores
    # -----------------------------------------------------------------------
    print("\n=== PART B: TASK 7 - EXPLAINABILITY & PERSISTENCE ===")
    rf_est = rf_grid.best_estimator_
    feat_names = rf_est.named_steps["prep"].get_feature_names_out()
    importances = rf_est.named_steps["clf"].feature_importances_
    top5_idx = np.argsort(importances)[::-1][:5]
    print("  Top 5 Random Forest Features:")
    for idx in top5_idx:
        print(f"    {feat_names[idx]:32s}: {importances[idx]:.4f}")

    lr_est = lr_grid.best_estimator_
    lr_coefs = dict(zip(lr_est.named_steps["prep"].get_feature_names_out(), lr_est.named_steps["clf"].coef_[0]))
    print("  Selected Logistic Regression Coefficients:")
    for key in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"    {key:32s}: {lr_coefs[key]:+.4f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)

    orig_probs = selected_model.predict_proba(test_df[ALL_FEATURES])[:, 1]
    reload_probs = reloaded.predict_proba(test_df[ALL_FEATURES])[:, 1]
    assert np.allclose(orig_probs, reload_probs, atol=1e-12), "Reloaded model predictions do not match!"
    print("  Verified joblib.dump / joblib.load reproduces exact test probabilities.")

    scores_out = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].values,
        "churn_probability": orig_probs,
        "churned": y_test,
    })
    scores_out.to_csv(os.path.join(OUT_DIR, "test_scores.csv"), index=False)
    print(f"  Saved outputs/test_scores.csv ({len(scores_out)} rows).")


if __name__ == "__main__":
    main()
