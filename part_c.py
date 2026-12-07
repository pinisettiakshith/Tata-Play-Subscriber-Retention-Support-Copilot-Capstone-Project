"""Part C: K-means customer segmentation, Ridge/Lasso spend regression, and revenue at risk."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"


def run_segmentation(subs: pd.DataFrame) -> pd.DataFrame:
    """Cluster subscribers into segments, profile them, and verify manual assignment."""
    print("=== PART C: TASK 1 & 2 - K-MEANS SEGMENTATION ===")
    seg_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(subs[seg_cols])

    print("  K | Inertia   | Silhouette")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"  {k} | {km.inertia_:9.1f} | {sil:.3f}")

    # Choose K=4 based on elbow + silhouette + business actionability
    chosen_k = 4
    km_final = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    subs = subs.copy()
    subs["segment_id"] = km_final.fit_predict(X_scaled)

    profile = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    # Identify Premium (highest mean recharge) and At-Risk (highest churn rate)
    prem_id = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
    risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    remaining = [i for i in range(chosen_k) if i not in (prem_id, risk_id)]
    # Differentiate remaining two by tenure/hours
    rem_df = profile[profile["segment_id"].isin(remaining)].sort_values("mean_tenure", ascending=False)
    loyal_std_id = int(rem_df.iloc[0]["segment_id"])
    budget_id = int(rem_df.iloc[1]["segment_id"])

    name_map = {
        prem_id: "Premium",
        risk_id: "At-Risk",
        loyal_std_id: "Loyal Standard",
        budget_id: "Budget Light",
    }
    subs["segment_name"] = subs["segment_id"].map(name_map)
    profile["segment_name"] = profile["segment_id"].map(name_map)

    print("\nChosen K=4 Segment Profile:")
    print(profile.to_string(index=False))

    # Hand assignment of new subscriber: tenure=4, hours=15, recharge=520
    new_sub = np.array([[4.0, 15.0, 520.0]])
    new_scaled = (new_sub - scaler.mean_) / scaler.scale_
    dists = np.linalg.norm(km_final.cluster_centers_ - new_scaled, axis=1)
    manual_cluster = int(np.argmin(dists))
    predict_cluster = int(km_final.predict(new_scaled)[0])
    assert manual_cluster == predict_cluster, "Hand assignment disagrees with kmeans.predict!"

    print("\nNew Subscriber Assignment (tenure=4, hours=15, recharge=520):")
    for cid, d in enumerate(dists):
        print(f"  Cluster {cid} ({name_map[cid]:14s}): distance = {d:.4f}")
    print(f"  Nearest cluster: {manual_cluster} ({name_map[manual_cluster]}) | kmeans.predict agrees: {predict_cluster == manual_cluster}")

    seg_out = subs[["subscriber_id", "segment_id", "segment_name"]]
    seg_out.to_csv(os.path.join(OUT_DIR, "segments.csv"), index=False)
    return seg_out


def run_spend_model(subs: pd.DataFrame) -> Pipeline:
    """Analyze collinearity, fit Linear/Ridge/Lasso spend models, and run stability test."""
    print("\n=== PART C: TASK 3 - COLLINEARITY & SPEND MODEL ===")
    corr_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    corr_mat = subs[corr_cols].corr()
    print("Correlation Matrix:\n", corr_mat.round(3).to_string())

    print("\nPairs with |r| > 0.90:")
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            r = corr_mat.iloc[i, j]
            if abs(r) > 0.90:
                print(f"  {corr_cols[i]} -- {corr_cols[j]}: {r:.3f}")

    active = subs[subs["churned"] == 0].copy()
    spend_feats = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    X = active[spend_feats]
    y = active["next_cycle_recharge_inr"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"\nActive subscribers split: {len(X_train)} train, {len(X_test)} test")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    ols_pipe.fit(X_train, y_train)

    ridge_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_gs.fit(X_train, y_train)

    lasso_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_gs.fit(X_train, y_train)

    for name, est, cv_r2, alpha_str in [
        ("LinearRegression", ols_pipe, np.nan, "N/A"),
        ("Ridge", ridge_gs.best_estimator_, ridge_gs.best_score_, str(ridge_gs.best_params_["reg__alpha"])),
        ("Lasso", lasso_gs.best_estimator_, lasso_gs.best_score_, str(lasso_gs.best_params_["reg__alpha"])),
    ]:
        preds = est.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"  {name:16s} | alpha={alpha_str:5s} | CV_R2={cv_r2:.4f} | Test_R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}")

    lasso_coefs = lasso_gs.best_estimator_.named_steps["reg"].coef_
    zero_feats = [f for f, c in zip(spend_feats, lasso_coefs) if c == 0.0]
    print("  Lasso exact-zero coefficients:", zero_feats)

    # Stability experiment across 5 subsamples (80% of X_train)
    hours_idx = spend_feats.index("hours_watched_per_week")
    ols_hours_coefs, ridge30_hours_coefs = [], []
    for k in range(5):
        sub_X = X_train.sample(frac=0.80, random_state=k)
        sub_y = y_train.loc[sub_X.index]

        p_ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(sub_X, sub_y)
        p_r30 = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(sub_X, sub_y)

        ols_hours_coefs.append(p_ols.named_steps["reg"].coef_[hours_idx])
        ridge30_hours_coefs.append(p_r30.named_steps["reg"].coef_[hours_idx])

    print(
        f"  Stability std (ddof=0) of hours_watched_per_week coef -> "
        f"OLS: {np.std(ols_hours_coefs, ddof=0):.2f} vs Ridge(alpha=30): {np.std(ridge30_hours_coefs, ddof=0):.2f}"
    )

    return ridge_gs.best_estimator_


def compute_revenue_at_risk(subs: pd.DataFrame, segments_df: pd.DataFrame, spend_model: Pipeline) -> None:
    """Rank 480 test subscribers by revenue at risk and export top 15."""
    print("\n=== PART C: TASK 4 - REVENUE AT RISK ===")
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    merged = test_scores.merge(subs.drop(columns=["churned"]), on="subscriber_id").merge(
        segments_df[["subscriber_id", "segment_name"]], on="subscriber_id"
    )

    spend_feats = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    merged["predicted_next_recharge_inr"] = np.round(spend_model.predict(merged[spend_feats]), 2)
    merged["revenue_at_risk_inr"] = np.round(
        merged["churn_probability"] * merged["predicted_next_recharge_inr"], 2
    )

    top15 = merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    out_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15[out_cols].to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)

    print(top15[out_cols].to_string(index=False))
    print(f"  Sum of top-15 revenue at risk: INR {top15['revenue_at_risk_inr'].sum():,.2f}")
    print(f"  Actual churners in top 15: {top15['churned'].sum()} of 15")


def main() -> None:
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    segments_df = run_segmentation(subs)
    spend_model = run_spend_model(subs)
    compute_revenue_at_risk(subs, segments_df, spend_model)


if __name__ == "__main__":
    main()
