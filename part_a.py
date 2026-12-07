"""Part A: Audit raw data, clean without imputing missing values, store in SQLite, and run SQL queries."""
import os
import re
import shutil
import sqlite3
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def audit_table(df: pd.DataFrame, name: str) -> None:
    """Print shape, dtypes, and missing counts/percentages for a raw DataFrame."""
    print(f"\n--- Audit: {name} (shape={df.shape}) ---")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


def main() -> None:
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs("sql", exist_ok=True)

    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)

    print("=== PART A: TASK 2 - RAW DATA AUDIT ===")
    audit_table(subs_raw, "subscribers.csv")
    audit_table(rech_raw, "recharges.csv")

    sub_dups = int(subs_raw.duplicated().sum())
    sub_distinct = int(subs_raw["subscriber_id"].nunique())
    blank_age = int(subs_raw["age"].isna().sum())
    bad_age = int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum())
    blank_pay = int(subs_raw["payment_mode"].isna().sum())
    distinct_cities = int(subs_raw["city"].nunique(dropna=True))
    distinct_auto = int(subs_raw["auto_renew"].nunique(dropna=True))
    blank_next = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

    print("\nSubscribers Key Audit Figures:")
    print(f"  Rows: {len(subs_raw)} | Exact duplicates: {sub_dups} | Distinct subscriber_id: {sub_distinct}")
    print(f"  Blank age: {blank_age} | Age outside 10-100: {bad_age} | Blank payment_mode: {blank_pay}")
    print(f"  Distinct raw city spellings: {distinct_cities} | Distinct raw auto_renew spellings: {distinct_auto}")
    print(f"  Blank next_cycle_recharge_inr: {blank_next}")

    rech_dups = int(rech_raw.duplicated().sum())
    rech_distinct = int(rech_raw["recharge_id"].nunique())
    non_numeric_amt = int(pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum())
    distinct_status = int(rech_raw["status"].nunique(dropna=True))
    orphan_rows = int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum())

    print("\nRecharges Key Audit Figures:")
    print(f"  Rows: {len(rech_raw)} | Exact duplicates: {rech_dups} | Distinct recharge_id: {rech_distinct}")
    print(f"  Non-plain numeric amount_inr: {non_numeric_amt} | Distinct raw status spellings: {distinct_status}")
    print(f"  Orphan rows (subscriber_id not in subscribers.csv): {orphan_rows}")

    # -----------------------------------------------------------------------
    # Task 3: Clean subscribers (do NOT impute missing values)
    # -----------------------------------------------------------------------
    print("\n=== PART A: TASK 3 - CLEAN SUBSCRIBERS ===")
    subs = subs_raw.drop_duplicates().copy()
    print(f"  Removed {len(subs_raw) - len(subs)} exact duplicate rows -> {len(subs)} remain.")

    city_map = {
        "chennai": "Chennai",
        "madras": "Chennai",
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata",
        "calcutta": "Kolkata",
    }
    raw_city_before = subs["city"].copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)
    city_changed = int((raw_city_before != subs["city"]).sum())
    print(f"  Standardized city spellings ({city_changed} values normalized):")
    print("   ", subs["city"].value_counts().to_dict())

    auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    raw_auto_before = subs["auto_renew"].copy()
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)
    auto_changed = int((raw_auto_before != subs["auto_renew"]).sum())
    print(f"  Standardized auto_renew ({auto_changed} values normalized): {subs['auto_renew'].value_counts().to_dict()}")

    invalid_age_mask = (subs["age"] < 10) | (subs["age"] > 100)
    age_nulled = int(invalid_age_mask.sum())
    subs.loc[invalid_age_mask, "age"] = pd.NA
    print(
        f"  Replaced {age_nulled} out-of-range ages with NaN -> "
        f"{int(subs['age'].isna().sum())} missing age, {int(subs['payment_mode'].isna().sum())} missing payment_mode remain."
    )
    print(f"  Churned subscribers: {int(subs['churned'].sum())} ({subs['churned'].mean() * 100:.2f}%)")

    # -----------------------------------------------------------------------
    # Task 4: Clean recharges (do NOT impute missing subscriber attributes)
    # -----------------------------------------------------------------------
    print("\n=== PART A: TASK 4 - CLEAN RECHARGES ===")
    rech = rech_raw.drop_duplicates().copy()
    dups_dropped = len(rech_raw) - len(rech)

    valid_sids = set(subs["subscriber_id"])
    orphan_mask = ~rech["subscriber_id"].isin(valid_sids)
    orphans_dropped = int(orphan_mask.sum())
    rech = rech[~orphan_mask].copy()
    print(f"  Dropped {dups_dropped} exact duplicates and {orphans_dropped} orphan rows -> {len(rech)} remain.")

    raw_status_before = rech["status"].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    status_changed = int((raw_status_before != rech["status"]).sum())

    num_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuilt_mask = num_amt.isna()
    rebuilt_count = int(rebuilt_mask.sum())
    monthly_lookup = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = num_amt.fillna(rech["subscriber_id"].map(monthly_lookup)).astype(int)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print(f"  Lower-cased status ({status_changed} values modified): {rech['status'].value_counts().to_dict()}")
    print(f"  Rebuilt {rebuilt_count} non-numeric amount_inr values from subscriber monthly_recharge_inr.")
    total_succ_amt = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"  Total successful recharge amount: INR {total_succ_amt:,}")

    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))
    plans = pd.read_csv(os.path.join(CLEAN_DIR, "plans.csv"))

    # -----------------------------------------------------------------------
    # Task 5: Store in SQLite and execute SQL queries
    # -----------------------------------------------------------------------
    print("\n=== PART A: TASK 5 - SQLITE STORAGE & QUERIES ===")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, index=False)
        rech.to_sql("recharges", conn, index=False)
        plans.to_sql("plans", conn, index=False)

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            raw_sql = f.read()
        statements = [s.strip() for s in raw_sql.split(";") if s.strip()]

        q1_df = pd.read_sql_query(statements[0], conn)
        print("\nQ1 - Revenue by Plan:")
        print(q1_df.to_string(index=False))

        # Confirm one row with pandas groupby
        succ_merged = rech[rech["status"] == "success"].merge(subs, on="subscriber_id").merge(plans, on="plan_id")
        prem_check = succ_merged[succ_merged["plan_name"] == "Premium"]["amount_inr"]
        prem_subs = succ_merged[succ_merged["plan_name"] == "Premium"]["subscriber_id"].nunique()
        print(
            f"  Pandas verification (Premium): sum={prem_check.sum()}, "
            f"avg={prem_check.mean():.2f}, distinct_subs={prem_subs}"
        )

        q2_df = pd.read_sql_query(statements[1], conn)
        zero_tenure = int((q2_df["tenure_months"] == 0).sum())
        print(f"\nQ2 - Subscribers with 0 successful recharges: {len(q2_df)} (of whom {zero_tenure} have tenure_months=0)")

        q3_df = pd.read_sql_query(statements[2], conn)
        rank1_counts = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        rownum1_counts = q3_df[q3_df["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        print("\nQ3 - Rank=1 subscriber counts per city:", rank1_counts)
        print("     Row_number=1 counts per city:    ", rownum1_counts)
        print("     Kolkata top 4 rows:")
        print(q3_df[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

        q4_df = pd.read_sql_query(statements[3], conn)
        print("\nQ4 - Running total for TP00010:")
        print(q4_df.to_string(index=False))


if __name__ == "__main__":
    main()
