import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

RISK_COLORS = {"high": "#D64545", "medium": "#E8A33D", "low": "#2E9E6B"}
SEGMENT_COLORS = {
    "Champions": "#2E6FBA",
    "Recent regulars": "#2E9E6B",
    "At-risk (slipping)": "#E8A33D",
    "Lost one-time buyers": "#8A8F98",
}
FEATURE_LABELS = {
    "recency": "Days since last order",
    "frequency": "Number of orders",
    "monetary": "Total spend (£)",
    "tenure": "Days since first order",
    "unique_products": "Different products bought",
    "avg_order_value": "Average order value (£)",
    "orders_last_90d": "Orders in the last 90 days of history",
}

st.set_page_config(page_title="Customer Intelligence", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .banner {background: linear-gradient(90deg, #1F4E78, #2E6FBA);
             padding: 1.2rem 1.5rem; border-radius: 12px; margin-bottom: 1rem;}
    .banner h1 {color: white; margin: 0; font-size: 1.9rem;}
    .banner p {color: white; margin: .3rem 0 0 0; opacity: .9;}
    </style>
    <div class="banner">
      <h1>Customer Intelligence Dashboard</h1>
      <p>Customer segments, churn risk and predicted value, with recommended retention actions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About this project")
    st.write(
        "Uses online retail transactions to group customers into segments, "
        "predict who may stop buying, and estimate their value over the next 90 days."
    )
    st.caption("Segments: K-Means on RFM (recency, frequency, monetary value).")
    st.caption("Churn and value: XGBoost models.")
    st.caption("Recommendations: retrieval from a retention playbook (RAG).")
    st.caption("Built with Python, PostgreSQL, FastAPI and Streamlit.")


def api_get(path):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=60)
    except requests.exceptions.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Check that it is running."
    if r.status_code == 404:
        return None, "Customer not found. Try another ID."
    if r.status_code != 200:
        return None, f"API error {r.status_code}"
    return r.json(), None


@st.cache_data(ttl=300, show_spinner="Loading overview...")
def load_overview():
    r = requests.get(f"{API_URL}/overview", timeout=60)
    r.raise_for_status()
    return r.json()


tab1, tab2 = st.tabs(["Business overview", "Customer lookup"])

# ---------------- Tab 1: overview ----------------
with tab1:
    try:
        ov = load_overview()
    except Exception:
        ov = None
        st.error(f"Cannot load the overview from {API_URL}. Check that the API is running.")

    if ov:
        k = ov["kpis"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers", f"{k['customers']:,}")
        c2.metric("High churn risk", f"{k['high_risk_customers']:,}",
                  help=f"{k['high_risk_share']:.0%} of all customers")
        c3.metric("Avg predicted 90-day value", f"£{k['avg_predicted_value']:,.2f}")
        c4.metric("Predicted value at risk", f"£{k['value_at_risk']:,.0f}",
                  help="Sum of predicted value for customers with high churn risk")

        seg = pd.DataFrame(ov["segments"])
        left, right = st.columns(2)

        with left:
            with st.container(border=True):
                st.subheader("Customers per segment")
                fig = px.bar(
                    seg, x="segment", y="customers", color="segment", text="customers",
                    color_discrete_map=SEGMENT_COLORS,
                    category_orders={"segment": list(SEGMENT_COLORS)},
                )
                fig.update_layout(showlegend=False, height=320,
                                  margin=dict(l=10, r=10, t=10, b=10),
                                  xaxis_title=None, yaxis_title=None)
                st.plotly_chart(fig)

        with right:
            with st.container(border=True):
                st.subheader("Churn risk levels")
                risk = pd.DataFrame({
                    "risk": list(ov["risk_counts"].keys()),
                    "customers": list(ov["risk_counts"].values()),
                })
                fig = px.pie(risk, names="risk", values="customers", hole=0.55,
                             color="risk", color_discrete_map=RISK_COLORS)
                fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig)

        with st.container(border=True):
            st.subheader("Segment profile")
            seg_table = seg.copy()
            seg_table["avg_churn_probability"] = seg_table["avg_churn_probability"] * 100
            st.dataframe(
                seg_table, hide_index=True,
                column_config={
                    "segment": "Segment",
                    "customers": st.column_config.NumberColumn("Customers", format="%d"),
                    "avg_recency": st.column_config.NumberColumn("Avg days since last order", format="%.0f"),
                    "avg_frequency": st.column_config.NumberColumn("Avg orders", format="%.1f"),
                    "avg_spend": st.column_config.NumberColumn("Avg total spend", format="£%.0f"),
                    "avg_churn_probability": st.column_config.ProgressColumn(
                        "Avg churn probability", min_value=0, max_value=100, format="%.0f%%"),
                },
            )

        with st.container(border=True):
            st.subheader("Priority list: valuable customers at risk")
            st.caption("High churn risk, sorted by predicted value. Contact these customers first.")
            pr = pd.DataFrame(ov["priority"])
            pr["churn_probability"] = pr["churn_probability"] * 100
            st.dataframe(
                pr, hide_index=True,
                column_config={
                    "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
                    "segment_name": "Segment",
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn probability", min_value=0, max_value=100, format="%.0f%%"),
                    "predicted_clv": st.column_config.NumberColumn("Predicted value", format="£%.2f"),
                    "advice": "Recommended action",
                },
            )

# ---------------- Tab 2: customer lookup ----------------
with tab2:
    col_in, _ = st.columns([1, 3])
    customer_id = col_in.number_input("Customer ID", min_value=1, step=1, value=12346)

    # The buttons only switch a flag on. The results stay on screen while you use the other button.
    b1, b2, _ = st.columns([1, 1.3, 4])
    if b1.button("Get prediction", type="primary"):
        st.session_state["show_prediction"] = True
    if b2.button("Generate recommendation"):
        st.session_state["show_recommendation"] = True

    if st.session_state.get("show_prediction"):
        d, err = api_get(f"/customers/{int(customer_id)}")
        if err:
            st.warning(err)
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Segment", d["segment"])
            m2.metric("Churn risk", d["churn_risk"].capitalize())
            m3.metric("Predicted 90-day value (GBP)", f"£{d['predicted_clv']:,.2f}")

            g_col, a_col = st.columns([1, 1])
            with g_col:
                with st.container(border=True):
                    st.subheader("Churn probability")
                    prob = d["churn_probability"] * 100
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number", value=prob, number={"suffix": "%"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": RISK_COLORS[d["churn_risk"]]},
                            "steps": [
                                {"range": [0, 40], "color": "#E3F4EB"},
                                {"range": [40, 70], "color": "#FBF0DA"},
                                {"range": [70, 100], "color": "#F8E1E1"},
                            ],
                        },
                    ))
                    fig.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=10))
                    st.plotly_chart(fig)

            with a_col:
                with st.container(border=True):
                    st.subheader("Recommended action")
                    st.info(d["advice"])
                    st.subheader("Customer details")
                    details = pd.DataFrame({
                        "Measure": [FEATURE_LABELS[k] for k in d["features"]],
                        "Value": [f"{v:,.2f}" for v in d["features"].values()],
                    })
                    st.dataframe(details, hide_index=True)

    if st.session_state.get("show_recommendation"):
        adv, adv_err = api_get(f"/advice/{int(customer_id)}")
        if adv_err:
            st.warning(adv_err)
        else:
            with st.container(border=True):
                st.subheader("Retention recommendation (RAG)")
                st.write(adv["explanation"])
                for action in adv["actions"]:
                    st.markdown(f"- {action}")
                if adv["sources"]:
                    st.caption("Retrieved from playbook sections: " + ", ".join(adv["sources"]))