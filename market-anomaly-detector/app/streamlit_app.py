"""
streamlit_app.py
----------------
Live interactive dashboard for the Market Anomaly Detector.
Shows real-time risk score, technical indicators, and SHAP explanations.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import shap
import yfinance as yf
from datetime import datetime, timedelta

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Market Anomaly Detector",
    page_icon="📈",
    layout="wide",
)

# ─────────────────────────────────────────────
# LOAD MODELS & DATA
# ─────────────────────────────────────────────

@st.cache_resource
def load_models():
    xgb_model     = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))
    iso_model     = joblib.load(os.path.join(MODELS_DIR, "isolation_forest.joblib"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "xgb_feature_names.joblib"))
    iso_features  = joblib.load(os.path.join(MODELS_DIR, "anomaly_features.joblib"))
    iso_scaler    = joblib.load(os.path.join(MODELS_DIR, "anomaly_scaler.joblib"))
    return xgb_model, iso_model, feature_names, iso_features, iso_scaler


@st.cache_data(ttl=3600)  # Refresh every hour
def fetch_live_data(ticker: str = "^GSPC", period: str = "2y"):
    df = yf.download(ticker, period=period, progress=False)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df.index.name = "date"
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to live data."""
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from src.data.preprocess import compute_returns, create_crash_label
    from src.features.technical_indicators import build_all_features

    df = compute_returns(df)
    df = build_all_features(df)
    return df.dropna()


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────

st.title("📈 Market Anomaly Detector & Crash Forecasting Engine")
st.markdown("""
Real-time market risk analysis using **XGBoost**, **Isolation Forest**, and **LSTM** on live S&P 500 data.  
Detects anomalous market regimes and forecasts high-risk periods before they escalate.
""")
st.markdown("---")

# ─────────────────────────────────────────────
# SIDEBAR CONTROLS
# ─────────────────────────────────────────────

st.sidebar.header("⚙️ Controls")

ticker_map = {
    "S&P 500 (^GSPC)": "^GSPC",
    "NASDAQ (^IXIC)": "^IXIC",
    "Apple (AAPL)": "AAPL",
    "Amazon (AMZN)": "AMZN",
    "Google (GOOGL)": "GOOGL",
}
selected_ticker_name = st.sidebar.selectbox("Select Market / Stock", list(ticker_map.keys()))
ticker = ticker_map[selected_ticker_name]

period      = st.sidebar.selectbox("Data Period", ["1y", "2y", "5y"], index=1)
risk_thresh = st.sidebar.slider("Risk Alert Threshold", 0.2, 0.8, 0.4, 0.05,
                                 help="Probability above which market is flagged as high-risk")

# ─────────────────────────────────────────────
# LOAD & SCORE
# ─────────────────────────────────────────────

try:
    xgb_model, iso_model, feature_names, iso_features, iso_scaler = load_models()

    with st.spinner("📡 Fetching live market data..."):
        df_raw      = fetch_live_data(ticker, period)
        df_featured = engineer_features(df_raw)

    # XGBoost risk score
    available   = [f for f in feature_names if f in df_featured.columns]
    X_live      = df_featured[available]
    risk_probs  = xgb_model.predict_proba(X_live)[:, 1]
    latest_risk = risk_probs[-1]

    # Isolation Forest anomaly score
    iso_avail   = [f for f in iso_features if f in df_featured.columns]
    X_iso       = iso_scaler.transform(df_featured[iso_avail])
    iso_scores  = -iso_model.score_samples(X_iso)   # Higher = more anomalous
    latest_iso  = iso_scores[-1]
    iso_threshold = np.percentile(iso_scores, 90)

    # ─────────────────────────────────────────────
    # TOP METRICS ROW
    # ─────────────────────────────────────────────

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        risk_pct = f"{latest_risk:.1%}"
        delta_label = "🔴 HIGH RISK" if latest_risk > risk_thresh else "🟢 LOW RISK"
        st.metric("Current Risk Score (XGBoost)", risk_pct, delta=delta_label)

    with col2:
        latest_price = df_featured["price"].iloc[-1]
        prev_price   = df_featured["price"].iloc[-2]
        price_chg    = (latest_price - prev_price) / prev_price
        st.metric("Latest Price", f"${latest_price:,.2f}", f"{price_chg:+.2%}")

    with col3:
        latest_vol = df_featured["vol_21d"].iloc[-1]
        st.metric("21-Day Volatility", f"{latest_vol:.1%}")

    with col4:
        is_anomaly = latest_iso > iso_threshold
        st.metric("Anomaly Flag (Isolation Forest)",
                  "⚠️ ANOMALOUS" if is_anomaly else "✅ NORMAL",
                  f"Score: {latest_iso:.3f}")

    st.markdown("---")

    # ─────────────────────────────────────────────
    # MAIN CHARTS
    # ─────────────────────────────────────────────

    left, right = st.columns([2, 1])

    with left:
        st.subheader("📊 Price & Risk Score")
        fig = go.Figure()

        # Price trace
        fig.add_trace(go.Scatter(
            x=df_featured.index, y=df_featured["price"],
            name="Price", line=dict(color="steelblue", width=1.5),
            yaxis="y1"
        ))

        # Risk probability
        risk_series = pd.Series(risk_probs, index=df_featured.index[-len(risk_probs):])
        fig.add_trace(go.Scatter(
            x=risk_series.index, y=risk_series,
            name="Risk Score", line=dict(color="red", width=1),
            yaxis="y2", fill="tozeroy", opacity=0.2
        ))

        fig.add_hline(y=risk_thresh, line_dash="dash", line_color="red",
                      annotation_text=f"Risk Threshold ({risk_thresh:.0%})", yref="y2")

        fig.update_layout(
            yaxis=dict(title="Price ($)"),
            yaxis2=dict(title="Risk Probability", overlaying="y", side="right",
                        range=[0, 1]),
            legend=dict(x=0.01, y=0.99),
            hovermode="x unified",
            height=400,
            margin=dict(t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("🔍 SHAP Explanation")
        st.caption("Why is this the current risk score?")

        explainer   = shap.TreeExplainer(xgb_model)
        latest_row  = X_live.iloc[[-1]]
        shap_vals   = explainer.shap_values(latest_row)[0]

        top_n   = 8
        indices = np.argsort(np.abs(shap_vals))[::-1][:top_n]
        names   = [available[i] for i in indices]
        values  = [shap_vals[i] for i in indices]
        colors  = ["#d32f2f" if v > 0 else "#388e3c" for v in values]

        fig2, ax = plt.subplots(figsize=(5, 4))
        ax.barh(names[::-1], values[::-1], color=colors[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"SHAP — Risk = {latest_risk:.1%}")
        ax.set_xlabel("Impact on Risk Score")
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    # ─────────────────────────────────────────────
    # VOLATILITY & INDICATORS
    # ─────────────────────────────────────────────

    st.markdown("---")
    st.subheader("📉 Technical Indicators")

    ind_col1, ind_col2, ind_col3 = st.columns(3)

    with ind_col1:
        latest_rsi = df_featured["rsi_14"].iloc[-1]
        rsi_color  = "red" if latest_rsi > 70 else ("green" if latest_rsi < 30 else "gray")
        st.metric("RSI (14)", f"{latest_rsi:.1f}",
                  delta="Overbought ⚠️" if latest_rsi > 70 else ("Oversold 📉" if latest_rsi < 30 else "Neutral"))

    with ind_col2:
        macd_val = df_featured["macd_histogram"].iloc[-1]
        st.metric("MACD Histogram", f"{macd_val:.4f}",
                  delta="Bullish" if macd_val > 0 else "Bearish")

    with ind_col3:
        dd = df_featured["drawdown"].iloc[-1]
        st.metric("Current Drawdown", f"{dd:.1%}")

    # Volatility surface
    vol_cols = [c for c in ["vol_5d", "vol_21d", "vol_63d"] if c in df_featured.columns]
    if vol_cols:
        fig3 = px.line(df_featured[vol_cols].tail(252),
                       title="Rolling Volatility (Last 12 Months)",
                       labels={"value": "Annualised Volatility", "index": "Date"})
        fig3.update_layout(height=300, margin=dict(t=40, b=20))
        st.plotly_chart(fig3, use_container_width=True)

    # Risk history table
    st.markdown("---")
    st.subheader("📋 Recent Risk Signals")
    recent = pd.DataFrame({
        "Date":       df_featured.index[-20:],
        "Price":      df_featured["price"].values[-20:].round(2),
        "Daily Ret":  (df_featured["simple_return"].values[-20:] * 100).round(2),
        "21d Vol":    (df_featured["vol_21d"].values[-20:] * 100).round(1),
        "Risk Score": (risk_probs[-20:] * 100).round(1),
        "Signal":     ["🔴 HIGH" if p > risk_thresh else "🟢 LOW" for p in risk_probs[-20:]],
    }).iloc[::-1]
    st.dataframe(recent.set_index("Date"), use_container_width=True)

except FileNotFoundError:
    st.warning("⚠️ No trained models found.")
    st.info("Run the training pipeline first:")
    st.code("""
python src/data/fetch_data.py
python src/models/xgb_classifier.py
python src/models/anomaly_detector.py
    """, language="bash")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────

st.markdown("---")
st.markdown("""
**Built by Ebrahim Kashif Jahangiri**  
MSc Data Science for Public Policy — Cornell University | MEng — Imperial College London  
[GitHub](https://github.com/YOUR_USERNAME/market-anomaly-detector)
""")
st.caption("⚠️ This tool is for educational and research purposes only. Not financial advice.")
