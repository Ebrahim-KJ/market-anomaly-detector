"""
preprocess.py
-------------
Cleans raw OHLCV data, computes returns, and creates
binary crash/high-risk labels for supervised classification.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed")
MODELS_DIR    = os.path.join(os.path.dirname(__file__), "../../models")

# A "high risk" period: forward 21-day drawdown exceeds this threshold
CRASH_THRESHOLD = -0.10   # -10% drawdown in next 21 trading days
VOLATILITY_WINDOW = 21    # Rolling volatility window (trading days)


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns and simple returns."""
    df = df.copy()
    price = df["close"] if "close" in df.columns else df["adj_close"]
    df["log_return"]    = np.log(price / price.shift(1))
    df["simple_return"] = price.pct_change()
    df["price"]         = price
    return df.dropna()


def create_crash_label(df: pd.DataFrame,
                        threshold: float = CRASH_THRESHOLD,
                        window: int = 21) -> pd.DataFrame:
    """
    Binary label: 1 = high risk period (next `window` days have >threshold% drawdown)
    This is forward-looking for training only — never used in live prediction.
    """
    df = df.copy()
    price = df["price"]

    # Rolling forward max drawdown
    future_min   = price.shift(-window).rolling(window).min()
    forward_draw = (future_min - price) / price
    df["at_risk"] = (forward_draw < threshold).astype(int)

    n_risk = df["at_risk"].sum()
    print(f"✅ Labels created: {n_risk} high-risk periods ({n_risk/len(df)*100:.1f}% of dataset)")
    return df


def normalize_features(df: pd.DataFrame,
                        feature_cols: list,
                        fit: bool = True) -> pd.DataFrame:
    """StandardScale numeric features."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")

    df = df.copy()
    if fit:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df


def split_by_date(df: pd.DataFrame,
                   train_end: str = "2019-12-31",
                   val_end: str   = "2021-12-31"):
    """
    Time-aware train/val/test split — never shuffle time series data.
    Train: up to 2019 | Val: 2020-2021 | Test: 2022+
    """
    train = df[df.index <= train_end]
    val   = df[(df.index > train_end) & (df.index <= val_end)]
    test  = df[df.index > val_end]

    print(f"✅ Split — Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


def full_preprocess_pipeline(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """Run the full preprocessing pipeline."""
    df = compute_returns(df)
    df = create_crash_label(df)
    df = df.dropna()
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(os.path.join(PROCESSED_DIR, "processed.csv"))
    return df


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
    from src.data.fetch_data import load_sp500

    df_raw = load_sp500()
    df     = full_preprocess_pipeline(df_raw)
    print(df.tail())
    print(f"\nFeatures: {list(df.columns)}")
