# Customer Segmentation, Churn Prediction and Retention Recommendation Platform

Turns about a million retail transactions into customer segments, churn risk, predicted 90-day value, and a recommended retention action for each customer.

![Overview](screenshots/overview.png)
![Customer lookup](screenshots/lookup.png)

## What it does
- Cleans 1,067,371 transactions down to 779,425 valid rows in PostgreSQL.
- Builds RFM features with a 90-day cutoff, so the model never sees the future.
- Segments customers into 4 groups with K-Means.
- Predicts churn with XGBoost (about 0.81 ROC-AUC, 84% recall) and 90-day value with an XGBoost regressor.
- Recommends actions by retrieving matching sections from a retention playbook (TF-IDF RAG), orchestrated with LangGraph.
- Serves everything through a FastAPI backend and a Streamlit dashboard.

## Tech stack
Python, SQL, PostgreSQL, Pandas, NumPy, Scikit-learn, XGBoost, FastAPI, Streamlit, Plotly, LangGraph, Docker Compose.

## Run with Docker
```
docker compose up --build
```
Dashboard: http://localhost:8501
API docs: http://localhost:8000/docs

## Project structure
- `notebooks/`: data loading, EDA, features, model training
- `api/`: FastAPI service
- `app/`: Streamlit dashboard
- `src/`: RAG retrieval and LangGraph workflow
- `docs/`: retention playbook
- `docker/`: database seed data and loader
- `models/`: trained models

## Notes and limits
- Data: Online Retail II (UK online retailer, 2009 to 2011).
- The simple Logistic Regression baseline reached about the same AUC as XGBoost.
- Retrieval matches words and tags, not meaning, and the advice is written from a template.