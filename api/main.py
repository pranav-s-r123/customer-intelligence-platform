
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import os
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, text
from src.rag import explain
from src.workflow import run as run_workflow

# ---------- Setup ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://pranavsr@localhost:5432/customer_db")
engine = create_engine(DATABASE_URL)

churn_model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")
clv_model = joblib.load(BASE_DIR / "models" / "clv_model.pkl")

FEATURES = [
    "recency", "frequency", "monetary", "tenure",
    "unique_products", "avg_order_value", "orders_last_90d",
]

# Update these if you retrain K-Means and the segment numbers change.
SEGMENT_NAMES = {
    0: "Lost one-time buyers",
    1: "Recent regulars",
    2: "Champions",
    3: "At-risk (slipping)",
}

BASE_QUERY = """
    SELECT f.*, s.segment
    FROM customer_features f
    LEFT JOIN customer_segments s ON s.customer_id = f.customer_id
"""

app = FastAPI(title="Customer Intelligence API")
_overview_cache = None


# ---------- Helper functions ----------
def risk_level(p):
    if p >= 0.7:
        return "high"
    if p >= 0.4:
        return "medium"
    return "low"


def get_advice(risk, segment_name):
    if risk == "high" and segment_name == "Champions":
        return "Offer early access and exclusive rewards instead of discounts."
    if risk == "high" and segment_name == "At-risk (slipping)":
        return "Send a personal win-back offer that mentions past favourite products."
    if risk == "high":
        return "Send a low-cost reminder and avoid heavy discounts."
    if risk == "medium":
        return "Suggest related products and a loyalty bonus for the next order."
    return "Keep regular communication and invite the customer to a referral programme."


def build_overview():
    with engine.connect() as conn:
        df = pd.read_sql(text(BASE_QUERY), conn)
        rfm = pd.read_sql(text("""
            SELECT r.customer_id, r.recency, r.frequency, r.monetary, s.segment
            FROM customer_rfm r
            JOIN customer_segments s ON s.customer_id = r.customer_id
        """), conn)

    df["churn_probability"] = churn_model.predict_proba(df[FEATURES])[:, 1]
    df["predicted_clv"] = np.clip(np.expm1(clv_model.predict(df[FEATURES])), 0, None)
    df["churn_risk"] = df["churn_probability"].apply(risk_level)
    df["segment_name"] = df["segment"].map(SEGMENT_NAMES).fillna("Unknown")
    df["advice"] = [get_advice(r, s) for r, s in zip(df["churn_risk"], df["segment_name"])]

    high = df[df["churn_risk"] == "high"]
    kpis = {
        "customers": int(len(df)),
        "high_risk_customers": int(len(high)),
        "high_risk_share": round(len(high) / len(df), 3),
        "avg_predicted_value": round(float(df["predicted_clv"].mean()), 2),
        "value_at_risk": round(float(high["predicted_clv"].sum()), 2),
    }
    risk_counts = {r: int((df["churn_risk"] == r).sum()) for r in ["high", "medium", "low"]}

    rfm = rfm[rfm["customer_id"].isin(df["customer_id"])].copy()
    rfm["segment_name"] = rfm["segment"].map(SEGMENT_NAMES).fillna("Unknown")
    churn_by_segment = df.groupby("segment_name")["churn_probability"].mean()

    segments = (
        rfm.groupby("segment_name")
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_spend=("monetary", "mean"),
        )
        .round(2)
        .join(churn_by_segment.round(2).rename("avg_churn_probability"))
        .reset_index()
        .rename(columns={"segment_name": "segment"})
        .to_dict("records")
    )

    priority = (
        high.sort_values("predicted_clv", ascending=False)
        .head(10)[["customer_id", "segment_name", "churn_probability", "predicted_clv", "advice"]]
        .round(3)
        .to_dict("records")
    )

    return {"kpis": kpis, "risk_counts": risk_counts, "segments": segments, "priority": priority}


# ---------- Endpoints ----------
@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/overview")
def overview():
    global _overview_cache
    if _overview_cache is None:
        _overview_cache = build_overview()
    return _overview_cache


@app.get("/customers/{customer_id}")
def get_customer(customer_id: int):
    query = text(BASE_QUERY + " WHERE f.customer_id = :cid")
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"cid": customer_id})

    if df.empty:
        raise HTTPException(status_code=404, detail="Customer not found")

    churn_prob = float(churn_model.predict_proba(df[FEATURES])[0, 1])
    clv = float(np.expm1(clv_model.predict(df[FEATURES])[0]))
    risk = risk_level(churn_prob)

    segment = None if pd.isna(df.loc[0, "segment"]) else int(df.loc[0, "segment"])
    segment_name = SEGMENT_NAMES.get(segment, "Unknown")

    return {
        "customer_id": customer_id,
        "segment": segment_name,
        "churn_probability": round(churn_prob, 3),
        "churn_risk": risk,
        "predicted_clv": round(max(clv, 0), 2),
        "advice": get_advice(risk, segment_name),
        "features": {k: round(float(df.loc[0, k]), 2) for k in FEATURES},
    }
@app.get("/advice/{customer_id}")
def advice(customer_id: int):
    profile = get_customer(customer_id)
    result = explain(profile)
    if not result["actions"]:
        result["actions"] = [profile["advice"]]
    return {**profile, "explanation": result["why"],
            "actions": result["actions"], "sources": result["sources"]}
@app.get("/advice/{customer_id}")
def advice(customer_id: int):
    profile = get_customer(customer_id)
    result = run_workflow(profile)
    return {**profile, "explanation": result["explanation"],
            "actions": result["actions"], "sources": result["sources"]}