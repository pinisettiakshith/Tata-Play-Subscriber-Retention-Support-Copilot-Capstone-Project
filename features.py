"""Shared feature engineering module imported by both Part B and copilot.py."""
import numpy as np
import pandas as pd

SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(subscribers_df: pd.DataFrame, recharges_df: pd.DataFrame) -> pd.DataFrame:
    """Join point-in-time recharge aggregates (as of 2026-03-31) to subscribers without imputing."""
    subs = subscribers_df.copy()
    rech = recharges_df.copy()

    if len(rech) > 0:
        rech["recharge_date_dt"] = pd.to_datetime(rech["recharge_date"])
        rech = rech[rech["recharge_date_dt"] <= SNAP_DATE].copy()

        succ = rech[rech["status"] == "success"]
        fail = rech[rech["status"] == "failed"]

        succ_counts = succ.groupby("subscriber_id").size().rename("n_success_6m")
        fail_counts = fail.groupby("subscriber_id").size().rename("n_failed_6m")
        last_succ = succ.groupby("subscriber_id")["recharge_date_dt"].max().rename("last_succ_date")

        subs = subs.merge(succ_counts, on="subscriber_id", how="left")
        subs = subs.merge(fail_counts, on="subscriber_id", how="left")
        subs = subs.merge(last_succ, on="subscriber_id", how="left")

        subs["n_success_6m"] = subs["n_success_6m"].fillna(0).astype(int)
        subs["n_failed_6m"] = subs["n_failed_6m"].fillna(0).astype(int)
        subs["recency_days"] = (SNAP_DATE - subs["last_succ_date"]).dt.days
        subs = subs.drop(columns=["last_succ_date"])
    else:
        subs["n_success_6m"] = 0
        subs["n_failed_6m"] = 0
        subs["recency_days"] = np.nan

    return subs
