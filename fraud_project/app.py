"""
SentinelPay AI — Real-Time Credit Card Fraud Detection Platform
------------------------------------------------------------------
A polished, interactive Streamlit application for detecting fraudulent
credit card transactions in real time and in batch, with a full
model-insights dashboard, a live geo fraud map, and a live transaction
simulator.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import time
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="SentinelPay AI | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------
# THEME / CUSTOM CSS
# ----------------------------------------------------------------------------
PRIMARY = "#0F9DB0"      # signature SentinelPay teal
PRIMARY_DARK = "#0B7583"
DANGER = "#FF4B5C"
SUCCESS = "#22C55E"
WARNING = "#F5A524"
BG_DARK = "#0E1420"
CARD_BG = "#161D2B"
TEXT_MUTED = "#8B95A7"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Poppins', sans-serif;
    }}

    .stApp {{
        background: linear-gradient(180deg, #0B1119 0%, #0E1420 100%);
    }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0B1119 0%, #101826 100%);
        border-right: 1px solid #1E2836;
    }}

    /* Hero header */
    @keyframes gradientShift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    @keyframes pulseDot {{
        0% {{ box-shadow: 0 0 0 0 rgba(255,75,92,0.6); }}
        70% {{ box-shadow: 0 0 0 8px rgba(255,75,92,0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(255,75,92,0); }}
    }}
    @keyframes floatIcon {{
        0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
        50% {{ transform: translateY(-6px) rotate(-4deg); }}
    }}
    @keyframes fadeInUp {{
        from {{ opacity: 0; transform: translateY(12px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .hero {{
        position: relative;
        overflow: hidden;
        background: linear-gradient(120deg, {PRIMARY_DARK} 0%, {PRIMARY} 45%, #14C7DB 75%, {PRIMARY_DARK} 100%);
        background-size: 300% 300%;
        animation: gradientShift 10s ease infinite;
        border-radius: 20px;
        padding: 32px 36px;
        margin-bottom: 22px;
        box-shadow: 0 12px 40px rgba(15, 157, 176, 0.3);
        animation: gradientShift 10s ease infinite, fadeInUp 0.6s ease;
    }}
    .hero-icon {{
        font-size: 42px;
        display: inline-block;
        animation: floatIcon 3.5s ease-in-out infinite;
        margin-right: 10px;
    }}
    .hero h1 {{
        color: white;
        font-weight: 800;
        font-size: 32px;
        margin: 0;
        display: inline-block;
        letter-spacing: -0.5px;
    }}
    .hero p {{
        color: rgba(255,255,255,0.92);
        margin: 6px 0 0 0;
        font-size: 15px;
        max-width: 650px;
    }}
    .badge {{
        display: inline-block;
        background: rgba(255,255,255,0.18);
        backdrop-filter: blur(4px);
        color: white;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 8px;
        border: 1px solid rgba(255,255,255,0.35);
    }}
    .live-dot {{
        display:inline-block;
        width:8px; height:8px;
        background:{DANGER};
        border-radius:50%;
        margin-right:6px;
        animation: pulseDot 1.6s infinite;
    }}

    /* KPI Cards */
    .kpi-card {{
        background: {CARD_BG};
        border: 1px solid #1E2836;
        border-radius: 16px;
        padding: 20px 22px;
        transition: 0.25s;
    }}
    .kpi-card:hover {{
        border-color: {PRIMARY};
        transform: translateY(-3px);
    }}
    .kpi-label {{
        color: {TEXT_MUTED};
        font-size: 13px;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .kpi-value {{
        color: white;
        font-size: 30px;
        font-weight: 800;
        margin-top: 4px;
    }}
    .kpi-delta-up {{ color: {SUCCESS}; font-size: 13px; font-weight: 600;}}
    .kpi-delta-down {{ color: {DANGER}; font-size: 13px; font-weight: 600;}}

    /* Section card */
    .panel {{
        background: {CARD_BG};
        border: 1px solid #1E2836;
        border-radius: 16px;
        padding: 22px 24px;
        margin-bottom: 18px;
    }}
    .panel h3 {{
        color: white;
        font-weight: 700;
        margin-top:0;
    }}

    /* Risk badges */
    .risk-high {{
        background: rgba(255,75,92,0.15);
        color: {DANGER};
        border: 1px solid {DANGER};
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        text-align: center;
    }}
    .risk-medium {{
        background: rgba(245,165,36,0.15);
        color: {WARNING};
        border: 1px solid {WARNING};
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        text-align: center;
    }}
    .risk-low {{
        background: rgba(34,197,94,0.15);
        color: {SUCCESS};
        border: 1px solid {SUCCESS};
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        text-align: center;
    }}

    h1, h2, h3, h4, p, label, span, div {{
        color: #E5EAF2;
    }}

    .stButton>button {{
        background: linear-gradient(120deg, {PRIMARY_DARK}, {PRIMARY});
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 22px;
        font-weight: 600;
        transition: 0.2s;
    }}
    .stButton>button:hover {{
        box-shadow: 0 6px 18px rgba(15,157,176,0.4);
        transform: translateY(-1px);
    }}

    footer {{visibility: hidden;}}
    #MainMenu {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# LOAD ARTIFACTS
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/fraud_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    le_merchant = joblib.load("model/merchant_encoder.pkl")
    with open("model/metrics.json") as f:
        metrics = json.load(f)
    return model, scaler, le_merchant, metrics

@st.cache_data
def load_data():
    return pd.read_csv("data/creditcard_transactions.csv")

model, scaler, le_merchant, metrics = load_artifacts()
df = load_data()
FEATURE_COLS = metrics["feature_cols"]

def predict_transaction(row_dict):
    """row_dict: raw feature values -> returns (label, probability)"""
    merchant_enc = le_merchant.transform([row_dict["merchant_category"]])[0]
    features = [
        row_dict["amount"], row_dict["hour"], row_dict["distance_from_home_km"],
        row_dict["distance_from_last_txn_km"], merchant_enc, row_dict["txns_last_24h"],
        row_dict["is_online"], row_dict["card_present"], row_dict["is_foreign_txn"],
        row_dict["account_age_days"]
    ]
    X = scaler.transform([features])
    proba = model.predict_proba(X)[0][1]
    label = int(proba >= 0.5)
    return label, proba

def risk_bucket(proba):
    if proba >= 0.7:
        return "HIGH RISK", "risk-high"
    elif proba >= 0.35:
        return "MEDIUM RISK", "risk-medium"
    else:
        return "LOW RISK", "risk-low"

# ----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom: 4px;">
        <div style="background:linear-gradient(135deg,{PRIMARY_DARK},{PRIMARY}); width:40px; height:40px; border-radius:11px;
                    display:flex; align-items:center; justify-content:center; font-size:21px;
                    box-shadow:0 4px 14px rgba(15,157,176,0.4);">🛡️</div>
        <div>
            <div style="font-weight:800; font-size:18px; color:white; letter-spacing:-0.3px;">SentinelPay <span style="color:{PRIMARY};">AI</span></div>
            <div style="font-size:11px; color:{TEXT_MUTED};">Real-Time Fraud Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Overview", "🌍 Live Feed", "⚡ Live Detection", "📂 Batch Analysis", "📊 Model Insights", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:12px; color:{TEXT_MUTED}; line-height:1.7;">
    <b style="color:white;">Engine:</b> Random Forest Classifier<br>
    <b style="color:white;">ROC-AUC:</b> {metrics['roc_auc']:.3f}<br>
    <b style="color:white;">F1-Score:</b> {metrics['f1_score']:.3f}<br>
    <b style="color:white;">Dataset:</b> {len(df):,} transactions
    </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# HERO HEADER (shown on every page)
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
    <span class="badge"><span class="live-dot"></span>LIVE MODEL ACTIVE</span><span class="badge">🧠 AI-POWERED</span>
    <div style="margin-top:10px;">
        <span class="hero-icon">🛡️</span><h1>SentinelPay AI</h1>
    </div>
    <p>An intelligent engine that analyzes spending behavior in real time to catch fraudulent credit card
    transactions before they cause damage — built to fight the growing wave of digital payment fraud.</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================
if page == "🏠 Overview":
    total_txn = len(df)
    total_fraud = int(df["is_fraud"].sum())
    fraud_rate = total_fraud / total_txn * 100
    avg_fraud_amt = df[df["is_fraud"] == 1]["amount"].mean()
    amount_at_risk = df[df["is_fraud"] == 1]["amount"].sum()

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (c1, "Total Transactions", f"{total_txn:,}", "All-time records"),
        (c2, "Fraud Detected", f"{total_fraud:,}", f"{fraud_rate:.2f}% of volume"),
        (c3, "Avg Fraud Amount", f"${avg_fraud_amt:,.0f}", "Per fraudulent txn"),
        (c4, "Amount Protected", f"${amount_at_risk:,.0f}", "Flagged & blocked"),
    ]
    for col, label, value, sub in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-delta-up">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.markdown('<div class="panel"><h3>📈 Transaction Volume Over Time</h3>', unsafe_allow_html=True)
        daily = df.groupby(["date", "is_fraud"]).size().reset_index(name="count")
        daily["Type"] = daily["is_fraud"].map({0: "Legitimate", 1: "Fraud"})
        fig = px.area(
            daily, x="date", y="count", color="Type",
            color_discrete_map={"Legitimate": PRIMARY, "Fraud": DANGER},
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#E5EAF2", legend_title_text="", height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(showgrid=False, title=""), yaxis=dict(showgrid=True, gridcolor="#1E2836", title="Transactions")
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel"><h3>🎯 Fraud by Merchant Category</h3>', unsafe_allow_html=True)
        cat = df[df["is_fraud"] == 1]["merchant_category"].value_counts().reset_index()
        cat.columns = ["Category", "Count"]
        fig2 = px.pie(cat, names="Category", values="Count", hole=0.55,
                      color_discrete_sequence=px.colors.sequential.Teal_r)
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#E5EAF2", height=340, showlegend=True,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel"><h3>🌍 Global Fraud Hotspots</h3>', unsafe_allow_html=True)
    fraud_geo = df[df["is_fraud"] == 1].groupby(["city", "country", "lat", "lon"]).size().reset_index(name="fraud_count")
    fig_map = px.scatter_geo(
        fraud_geo, lat="lat", lon="lon", size="fraud_count", color="fraud_count",
        hover_name="city", hover_data={"country": True, "fraud_count": True, "lat": False, "lon": False},
        color_continuous_scale=["#F5A524", DANGER], projection="natural earth"
    )
    fig_map.update_geos(
        bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#1A2332",
        showocean=True, oceancolor="#0E1420", showcountries=True, countrycolor="#2A3644",
        showframe=False, coastlinecolor="#2A3644"
    )
    fig_map.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font_color="#E5EAF2", height=380,
        margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(title="Fraud Count")
    )
    st.plotly_chart(fig_map, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="panel"><h3>🕐 Fraud Frequency by Hour</h3>', unsafe_allow_html=True)
        hourly = df[df["is_fraud"] == 1].groupby("hour").size().reset_index(name="count")
        fig3 = px.bar(hourly, x="hour", y="count", color_discrete_sequence=[DANGER])
        fig3.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#E5EAF2", height=300, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="Hour of Day", showgrid=False), yaxis=dict(title="Fraud Count", gridcolor="#1E2836")
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col4:
        st.markdown('<div class="panel"><h3>💰 Amount Distribution: Fraud vs Legit</h3>', unsafe_allow_html=True)
        fig4 = px.box(df, x="is_fraud", y="amount", color="is_fraud",
                      color_discrete_map={0: PRIMARY, 1: DANGER})
        fig4.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#E5EAF2", height=300, showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(tickvals=[0, 1], ticktext=["Legit", "Fraud"], title=""),
            yaxis=dict(title="Amount ($)", gridcolor="#1E2836")
        )
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# PAGE: LIVE FEED SIMULATOR
# ============================================================================
elif page == "🌍 Live Feed":
    st.markdown('<div class="panel"><h3>🌍 Live Transaction Feed Simulator</h3>', unsafe_allow_html=True)
    st.write("Watch the AI engine score incoming transactions in real time, exactly like a live bank monitoring system.")

    colA, colB = st.columns([1, 3])
    with colA:
        n_events = st.slider("Transactions to stream", 5, 30, 12)
        speed = st.select_slider("Stream speed", options=["Slow", "Normal", "Fast"], value="Normal")
        delay = {"Slow": 0.9, "Normal": 0.5, "Fast": 0.2}[speed]
        run_sim = st.button("▶️ Start Live Simulation")

    with colB:
        stat_placeholder = st.empty()
        feed_placeholder = st.container()

    if run_sim:
        sample = df.sample(n_events).reset_index(drop=True)
        flagged, cleared, total_amt_saved = 0, 0, 0.0
        log_rows = []

        stat_cols = stat_placeholder.columns(3)
        m1 = stat_cols[0].empty()
        m2 = stat_cols[1].empty()
        m3 = stat_cols[2].empty()

        rows_container = feed_placeholder.empty()

        for i, row in sample.iterrows():
            row_dict = {
                "amount": row["amount"], "hour": row["hour"],
                "distance_from_home_km": row["distance_from_home_km"],
                "distance_from_last_txn_km": row["distance_from_last_txn_km"],
                "merchant_category": row["merchant_category"], "txns_last_24h": row["txns_last_24h"],
                "is_online": row["is_online"], "card_present": row["card_present"],
                "is_foreign_txn": row["is_foreign_txn"], "account_age_days": row["account_age_days"]
            }
            label, proba = predict_transaction(row_dict)
            bucket_text, bucket_class = risk_bucket(proba)

            if label == 1:
                flagged += 1
                total_amt_saved += row["amount"]
                st.toast(f"🚨 Fraud blocked: {row['transaction_id']} (${row['amount']:.0f}) in {row['city']}", icon="🚨")
            else:
                cleared += 1

            log_rows.insert(0, {
                "Txn ID": row["transaction_id"],
                "City": f"{row['city']}, {row['country']}",
                "Amount": f"${row['amount']:.2f}",
                "Merchant": row["merchant_category"],
                "Risk": f"{proba*100:.1f}%",
                "Status": "🚨 FRAUD - BLOCKED" if label == 1 else "✅ APPROVED"
            })

            m1.markdown(f'<div class="kpi-card"><div class="kpi-label">Scanned</div><div class="kpi-value" style="font-size:24px;">{i+1}/{n_events}</div></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="kpi-card"><div class="kpi-label">Fraud Blocked</div><div class="kpi-value" style="font-size:24px; color:{DANGER};">{flagged}</div></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="kpi-card"><div class="kpi-label">Amount Protected</div><div class="kpi-value" style="font-size:24px; color:{SUCCESS};">${total_amt_saved:,.0f}</div></div>', unsafe_allow_html=True)

            log_df = pd.DataFrame(log_rows)
            rows_container.dataframe(log_df, use_container_width=True, height=420)

            time.sleep(delay)

        st.success(f"✅ Simulation complete — {flagged} fraudulent transactions blocked out of {n_events} scanned.")

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# PAGE: LIVE DETECTION
# ============================================================================
elif page == "⚡ Live Detection":
    st.markdown('<div class="panel"><h3>⚡ Real-Time Transaction Risk Check</h3>', unsafe_allow_html=True)
    st.write("Enter transaction details below to instantly score its fraud risk.")

    with st.form("live_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=120.0, step=10.0)
            hour = st.slider("Hour of Transaction (0-23)", 0, 23, 14)
            merchant = st.selectbox("Merchant Category", sorted(df["merchant_category"].unique()))
        with c2:
            distance_home = st.number_input("Distance from Home (km)", min_value=0.0, value=8.0, step=1.0)
            distance_last = st.number_input("Distance from Last Transaction (km)", min_value=0.0, value=3.0, step=1.0)
            txns_24h = st.slider("Transactions in Last 24h", 0, 20, 2)
        with c3:
            is_online = st.selectbox("Transaction Type", ["In-Person", "Online"]) == "Online"
            card_present = st.selectbox("Card Present?", ["Yes", "No"]) == "Yes"
            is_foreign = st.selectbox("Foreign Transaction?", ["No", "Yes"]) == "Yes"
            account_age = st.slider("Account Age (days)", 1, 3650, 900)

        submitted = st.form_submit_button("🔍 Analyze Transaction")

    if submitted:
        row = {
            "amount": amount, "hour": hour, "distance_from_home_km": distance_home,
            "distance_from_last_txn_km": distance_last, "merchant_category": merchant,
            "txns_last_24h": txns_24h, "is_online": int(is_online),
            "card_present": int(card_present), "is_foreign_txn": int(is_foreign),
            "account_age_days": account_age
        }
        label, proba = predict_transaction(row)
        bucket_text, bucket_class = risk_bucket(proba)

        st.write("")
        rc1, rc2 = st.columns([1, 1.4])
        with rc1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={'suffix': "%", 'font': {'color': 'white', 'size': 40}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': "#8B95A7"},
                    'bar': {'color': DANGER if proba >= 0.5 else PRIMARY},
                    'bgcolor': "#161D2B",
                    'steps': [
                        {'range': [0, 35], 'color': 'rgba(34,197,94,0.2)'},
                        {'range': [35, 70], 'color': 'rgba(245,165,36,0.2)'},
                        {'range': [70, 100], 'color': 'rgba(255,75,92,0.2)'},
                    ],
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=280,
                margin=dict(l=20, r=20, t=30, b=10)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.markdown(f'<div class="{bucket_class}">{bucket_text} — {proba*100:.1f}% fraud probability</div>', unsafe_allow_html=True)

        with rc2:
            st.markdown("#### 🔬 Key Contributing Factors")
            fi = metrics["feature_importance"]
            top_factors = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
            fig_imp = px.bar(
                x=[v for k, v in top_factors], y=[k.replace("_", " ").title() for k, v in top_factors],
                orientation="h", color_discrete_sequence=[PRIMARY]
            )
            fig_imp.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#E5EAF2", height=260, margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(title="Model Importance", gridcolor="#1E2836"), yaxis=dict(title="")
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            if label == 1:
                st.error("🚨 **Recommendation:** Hold transaction and trigger manual review / OTP verification.")
            else:
                st.success("✅ **Recommendation:** Transaction looks safe. Proceed normally.")

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# PAGE: BATCH ANALYSIS
# ============================================================================
elif page == "📂 Batch Analysis":
    st.markdown('<div class="panel"><h3>📂 Batch Transaction Analysis</h3>', unsafe_allow_html=True)
    st.write("Upload a CSV of transactions to scan them all at once. Required columns match the sample dataset.")

    with st.expander("📄 See required CSV column format"):
        st.code(", ".join(["amount", "hour", "distance_from_home_km", "distance_from_last_txn_km",
                            "merchant_category", "txns_last_24h", "is_online", "card_present",
                            "is_foreign_txn", "account_age_days"]))
        sample = df[["amount", "hour", "distance_from_home_km", "distance_from_last_txn_km",
                     "merchant_category", "txns_last_24h", "is_online", "card_present",
                     "is_foreign_txn", "account_age_days"]].head(5)
        st.dataframe(sample, use_container_width=True)

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    use_sample = st.button("▶️ Or run demo scan on sample data (100 random transactions)")

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        batch_df = df.sample(100, random_state=1).reset_index(drop=True)

    if batch_df is not None:
        required_cols = ["amount", "hour", "distance_from_home_km", "distance_from_last_txn_km",
                          "merchant_category", "txns_last_24h", "is_online", "card_present",
                          "is_foreign_txn", "account_age_days"]
        missing = [c for c in required_cols if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            merchant_enc = le_merchant.transform(batch_df["merchant_category"])
            X_batch = batch_df[["amount", "hour", "distance_from_home_km", "distance_from_last_txn_km"]].copy()
            X_batch["merchant_category_enc"] = merchant_enc
            for c in ["txns_last_24h", "is_online", "card_present", "is_foreign_txn", "account_age_days"]:
                X_batch[c] = batch_df[c]
            X_batch = X_batch[FEATURE_COLS]
            X_scaled = scaler.transform(X_batch)
            batch_df["fraud_probability"] = model.predict_proba(X_scaled)[:, 1]
            batch_df["prediction"] = np.where(batch_df["fraud_probability"] >= 0.5, "🚨 FRAUD", "✅ Legit")

            n_flagged = (batch_df["prediction"] == "🚨 FRAUD").sum()
            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions Scanned", len(batch_df))
            c2.metric("Flagged as Fraud", int(n_flagged))
            c3.metric("Flag Rate", f"{n_flagged/len(batch_df)*100:.1f}%")

            st.write("")
            display_df = batch_df.sort_values("fraud_probability", ascending=False)
            st.dataframe(
                display_df.style.background_gradient(subset=["fraud_probability"], cmap="RdYlGn_r"),
                use_container_width=True, height=420
            )

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results as CSV", csv_out, "fraud_scan_results.csv", "text/csv")

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# PAGE: MODEL INSIGHTS
# ============================================================================
elif page == "📊 Model Insights":
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="panel"><h3>📉 ROC Curve</h3>', unsafe_allow_html=True)
        fpr = metrics["roc_curve"]["fpr"]
        tpr = metrics["roc_curve"]["tpr"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=PRIMARY, width=3), name="ROC"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#555", dash="dash"), name="Random"))
        fig_roc.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#E5EAF2",
            height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
            xaxis=dict(title="False Positive Rate", gridcolor="#1E2836"),
            yaxis=dict(title="True Positive Rate", gridcolor="#1E2836")
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        st.caption(f"AUC = {metrics['roc_auc']:.4f}")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel"><h3>🧩 Confusion Matrix</h3>', unsafe_allow_html=True)
        cm = np.array(metrics["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Teal",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Legit", "Fraud"], y=["Legit", "Fraud"]
        )
        fig_cm.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#E5EAF2",
            height=320, margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="panel"><h3>🏆 Feature Importance</h3>', unsafe_allow_html=True)
        fi = metrics["feature_importance"]
        fi_sorted = sorted(fi.items(), key=lambda x: x[1])
        fig_fi = px.bar(
            x=[v for k, v in fi_sorted], y=[k.replace("_", " ").title() for k, v in fi_sorted],
            orientation="h", color_discrete_sequence=[PRIMARY]
        )
        fig_fi.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#E5EAF2",
            height=340, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(title="Importance", gridcolor="#1E2836"), yaxis=dict(title="")
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown('<div class="panel"><h3>📋 Classification Report</h3>', unsafe_allow_html=True)
        report = metrics["classification_report"]
        rep_df = pd.DataFrame(report).T.round(3)
        rep_df = rep_df.loc[["0", "1", "accuracy", "macro avg", "weighted avg"]] if "accuracy" in rep_df.index else rep_df
        st.dataframe(rep_df, use_container_width=True, height=250)
        st.markdown(f"""
        <div style="display:flex; gap:14px; margin-top:10px;">
            <div class="kpi-card" style="flex:1;">
                <div class="kpi-label">F1 Score</div>
                <div class="kpi-value" style="font-size:22px;">{metrics['f1_score']:.3f}</div>
            </div>
            <div class="kpi-card" style="flex:1;">
                <div class="kpi-label">ROC-AUC</div>
                <div class="kpi-value" style="font-size:22px;">{metrics['roc_auc']:.3f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# PAGE: ABOUT
# ============================================================================
elif page == "ℹ️ About":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### 🛡️ Why This Platform Exists")
    st.write("""
Credit card fraud is one of the fastest-growing threats in digital payments — billions of dollars
are lost every year to stolen cards, cloned data, and account takeovers, and most victims only
find out **after** the damage is done. Traditional rule-based checks are too slow and too rigid to
keep up with how fast fraud patterns evolve.

**SentinelPay AI** was built to solve exactly that problem: a machine learning engine that studies
the *behavior* behind a transaction — where it happened, how much, how fast, how far from home —
and scores its fraud risk **instantly**, the same way real banks and payment processors defend
their customers.
""")
    st.markdown("#### 🚀 Key Features")
    features = [
        "✅ Real-time single-transaction risk scoring with a visual gauge",
        "✅ Live transaction feed simulator with instant fraud alerts (toast notifications)",
        "✅ Global fraud hotspot map showing where suspicious activity originates",
        "✅ Batch CSV upload for scanning thousands of transactions at once",
        "✅ Interactive analytics dashboard (trends, categories, hourly patterns)",
        "✅ Full model-performance panel: ROC curve, confusion matrix, feature importance",
        "✅ Downloadable fraud scan reports (CSV)",
        "✅ Color-coded risk levels (Low / Medium / High) with action recommendations",
        "✅ Modern, animated, dark-themed UI built with Streamlit + Plotly",
    ]
    for f in features:
        st.markdown(f"- {f}")

    st.markdown("#### 🧠 Tech Stack")
    st.markdown("""
    | Layer | Technology |
    |---|---|
    | ML Model | Random Forest Classifier (scikit-learn) |
    | Data Processing | Pandas, NumPy |
    | Dashboard / GUI | Streamlit |
    | Visualizations | Plotly |
    | Deployment Ready | Streamlit Cloud / Docker |
    """)

    st.markdown("#### 📌 How It Works")
    st.write("""
    1. Historical transaction data (amount, time, location, merchant, device behavior) is used to train a
       Random Forest model that learns patterns distinguishing genuine transactions from fraudulent ones.
    2. New transactions are scored instantly — the model outputs a fraud probability between 0% and 100%.
    3. Transactions above the risk threshold are flagged for manual review or automatic hold,
       exactly like real-world bank fraud engines.
    """)

    st.info("💡 **Note:** This demo uses a synthetically generated dataset that mimics real fraud patterns, since real banking data is private and regulated.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="text-align:center; padding:20px; color:{TEXT_MUTED}; font-size:13px;">
        SentinelPay AI &nbsp;|&nbsp; Real-Time Fraud Detection Platform &nbsp;|&nbsp; {datetime.now().year}
    </div>
    """, unsafe_allow_html=True)
