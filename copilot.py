"""Part D Task 5: End-to-end Retention Brief Generator combining SQLite, Churn Model, Segments, and RAG."""
import glob
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from features import ALL_FEATURES, build_features
from llm_client import call_llm
from part_d_pipelines import build_policy_collection, retrieve

DB_PATH = os.path.join("data", "tataplay.db")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> str:
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low (<0.20)."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id: str,
    conn: sqlite3.Connection,
    churn_model,
    priority_df: pd.DataFrame,
    segments_df: pd.DataFrame,
    policy_col,
    valid_policy_files: set[str],
) -> dict:
    """Build and validate a policy-grounded retention brief for a single subscriber."""
    # (i) Read subscriber & recharge records from SQLite database
    sub_sql = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,)
    )
    rech_sql = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,)
    )
    feat_df = build_features(sub_sql, rech_sql)
    feat_df = feat_df.replace({None: np.nan})

    tenure_months = int(feat_df.iloc[0]["tenure_months"])
    n_failed_6m = int(feat_df.iloc[0]["n_failed_6m"])

    # (ii) Re-score with saved churn_model.joblib and verify match with retention_priority.csv
    rescore_prob = float(churn_model.predict_proba(feat_df[ALL_FEATURES])[0, 1])
    file_prob = float(
        priority_df.loc[priority_df["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0]
    )
    assert abs(rescore_prob - file_prob) < 1e-4, (
        f"Probability mismatch for {subscriber_id}: {rescore_prob} vs {file_prob}"
    )
    risk_band = derive_risk_band(rescore_prob)

    # (iii) Read segment name from outputs/segments.csv
    segment_name = str(
        segments_df.loc[segments_df["subscriber_id"] == subscriber_id, "segment_name"].iloc[0]
    )

    # (iv) Retrieve top-3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    hits = retrieve(policy_col, query, k=3)
    ctx_blocks = "\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Construct prompt and call LLM with parse + consistency validation retry loop
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only using only the policy context provided.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed_6m}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{ctx_blocks}"
    )

    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    brief_obj = None
    for _ in range(3):
        raw_reply = call_llm(msgs)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: got {candidate.subscriber_id}, expected {subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: got {candidate.risk_band}, expected {risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Invalid policy_source: {candidate.policy_source}")
            brief_obj = candidate
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            msgs.append({"role": "assistant", "content": raw_reply})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to produce valid retention brief for {subscriber_id}")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(rescore_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed_6m,
            "segment": segment_name,
        },
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def main() -> None:
    print("=== PART D: TASK 5 - RETENTION COPILOT BRIEFS ===")
    mock_llm.reset()
    churn_model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    priority_df = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    segments_df = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    policy_col, _ = build_policy_collection("copilot_policies", size=400, overlap=60)
    valid_files = {os.path.basename(p) for p in glob.glob(os.path.join(POL_DIR, "*.txt"))}

    all_briefs = []
    with sqlite3.connect(DB_PATH) as conn:
        for sid in priority_df["subscriber_id"]:
            record = build_brief(
                subscriber_id=sid,
                conn=conn,
                churn_model=churn_model,
                priority_df=priority_df,
                segments_df=segments_df,
                policy_col=policy_col,
                valid_policy_files=valid_files,
            )
            all_briefs.append(record)

    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in all_briefs:
            f.write(json.dumps(item) + "\n")

    risk_counts = pd.Series([b["brief"]["risk_band"] for b in all_briefs]).value_counts().to_dict()
    action_counts = pd.Series([b["brief"]["recommended_action"] for b in all_briefs]).value_counts().to_dict()
    sources = {b["brief"]["policy_source"] for b in all_briefs}

    print(f"  Valid & consistent briefs generated: {len(all_briefs)}/15")
    print(f"  Risk band counts: {risk_counts}")
    print(f"  Recommended action counts: {action_counts}")
    print(f"  Policy sources used: {sources}")


if __name__ == "__main__":
    main()
