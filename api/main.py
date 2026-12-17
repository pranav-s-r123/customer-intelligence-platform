from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, text

# ---------- Part 1: setup ----------
BASE_DIR = Path(__file__).resolve().parent.parent
engine = create_engine("postgresql+psycopg://pranavsr@localhost:5432/customer_db")

churn_model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")
clv_model = joblib.load(BASE_DIR / "models" / "clv_model.pkl")

FEATURES = [
    "recency", "frequency", "monetary", "tenure",
    "unique_products", "avg_order_value", "orders_last_90d",
]

# These names come from your segment table. Update them if you retrain K-Means.
SEGMENT_NAMES = {
    0: "Lost one-time buyers",
    1: "Recent regulars",
    2: "Champions",
    3: "At-risk (slipping)",
}

app = FastAPI(title="Customer Intelligence API")


# ---------- Part 2: helper functions ----------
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


# ---------- Part 3: endpoints ----------
@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/customers/{customer_id}")
def get_customer(customer_id: int):
    query = text("""
        SELECT f.*, s.segment
        FROM customer_features f
        LEFT JOIN customer_segments s ON s.customer_id = f.customer_id
        WHERE f.customer_id = :cid
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"cid": customer_id})

    if df.empty:
        raise HTTPException(status_code=404, detail="Customer not found")

    churn_prob = float(churn_model.predict_proba(df[FEATURES])[0, 1])
    clv = float(np.expm1(clv_model.predict(df[FEATURES]))[0])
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
    }