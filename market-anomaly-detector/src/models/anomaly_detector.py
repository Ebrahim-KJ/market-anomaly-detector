"""
anomaly_detector.py
-------------------
Unsupervised anomaly detection using Isolation Forest.
Detects unusual market regimes without needing labelled data —
complementing the supervised XGBoost classifier.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.data.fetch_data import load_sp500
from src.data.preprocess import full_preprocess_pipeline
from src.features.technical_indicators import build_all_features

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../../models")
PLOTS_DIR  = os.path.join(os.path.dirname(__file__), "../../plots")

# Features most relevant for regime detection
ANOMALY_FEATURES = [
    "log_return", "vol_5d", "vol_21d", "vol_ratio",
    "rsi_14", "macd_histogram", "bb_width", "drawdown",
    "skewness", "kurtosis", "vol_zscore"
]

# Known crash periods for validation
KNOWN_CRASHES = [
    ("2000-03-01", "2002-10-01", "Dot-com Crash"),
    ("2008-09-01", "2009-03-01", "Global Financial Crisis"),
    ("2020-02-15", "2020-03-23", "COVID Crash"),
    ("2022-01-01", "2022-10-01", "2022 Bear Market"),
]


def train_isolation_forest(X: np.ndarray, contamination: float = 0.05):
    """
    Train Isolation Forest.
    contamination = expected proportion of anomalies (5% here).
    """
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X)
    return model


def plot_anomalies(df: pd.DataFrame, anomaly_scores: np.ndarray,
                   anomaly_flags: np.ndarray):
    """Visualise detected anomalies overlaid on price chart."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("Market Anomaly Detection — Isolation Forest", fontsize=14, fontweight="bold")

    # Panel 1: Price with anomaly highlights
    axes[0].plot(df.index, df["price"], color="steelblue", linewidth=0.8, label="S&P 500")
    anomaly_dates = df.index[anomaly_flags == -1]
    anomaly_prices = df["price"][anomaly_flags == -1]
    axes[0].scatter(anomaly_dates, anomaly_prices, color="red", s=8, alpha=0.6,
                    zorder=5, label="Detected Anomaly")

    for start, end, label in KNOWN_CRASHES:
        axes[0].axvspan(pd.Timestamp(start), pd.Timestamp(end),
                        alpha=0.15, color="red", label=label)

    axes[0].set_ylabel("Price")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].set_title("S&P 500 Price with Detected Anomalies")

    # Panel 2: Anomaly score (lower = more anomalous)
    axes[1].plot(df.index, -anomaly_scores, color="darkorange", linewidth=0.7)
    axes[1].axhline(y=0, color="red", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Anomaly Score")
    axes[1].set_title("Isolation Forest Anomaly Score (Higher = More Anomalous)")

    # Panel 3: Rolling volatility
    if "vol_21d" in df.columns:
        axes[2].plot(df.index, df["vol_21d"], color="purple", linewidth=0.7)
        axes[2].set_ylabel("21d Volatility")
        axes[2].set_title("21-Day Realised Volatility")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "anomaly_detection.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


def evaluate_against_crashes(df: pd.DataFrame, anomaly_flags: np.ndarray) -> pd.DataFrame:
    """
    Check what % of known crash periods were flagged as anomalous.
    This validates the unsupervised model against ground truth.
    """
    results = []
    for start, end, name in KNOWN_CRASHES:
        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        if mask.sum() == 0:
            continue
        crash_flags = anomaly_flags[mask]
        detection_rate = (crash_flags == -1).mean()
        results.append({
            "Crash Period": name,
            "Date Range": f"{start} → {end}",
            "Detection Rate": f"{detection_rate:.1%}",
            "Days Flagged": (crash_flags == -1).sum(),
            "Total Days": mask.sum()
        })

    result_df = pd.DataFrame(results)
    print("\n📊 Crash Detection Validation:")
    print(result_df.to_string(index=False))
    return result_df


def run_anomaly_detection():
    """Full anomaly detection pipeline."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("📥 Loading data...")
    df_raw       = load_sp500()
    df_processed = full_preprocess_pipeline(df_raw)
    df_featured  = build_all_features(df_processed)

    # Prepare features
    available  = [f for f in ANOMALY_FEATURES if f in df_featured.columns]
    X_raw      = df_featured[available].values
    scaler     = StandardScaler()
    X_scaled   = scaler.fit_transform(X_raw)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "anomaly_scaler.joblib"))
    joblib.dump(available, os.path.join(MODELS_DIR, "anomaly_features.joblib"))

    print(f"\n🔍 Training Isolation Forest on {len(X_scaled)} observations...")
    model = train_isolation_forest(X_scaled, contamination=0.05)
    joblib.dump(model, os.path.join(MODELS_DIR, "isolation_forest.joblib"))

    anomaly_flags  = model.predict(X_scaled)          # -1 = anomaly, 1 = normal
    anomaly_scores = model.score_samples(X_scaled)     # Lower = more anomalous

    n_anomalies = (anomaly_flags == -1).sum()
    print(f"✅ Detected {n_anomalies} anomalous days ({n_anomalies/len(anomaly_flags)*100:.1f}%)")

    # Validate against known crashes
    evaluate_against_crashes(df_featured, anomaly_flags)

    # Plot
    plot_anomalies(df_featured, anomaly_scores, anomaly_flags)
    print(f"\n✅ Isolation Forest saved to {MODELS_DIR}/isolation_forest.joblib")


if __name__ == "__main__":
    run_anomaly_detection()
