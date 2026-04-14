"""
technical_indicators.py
-----------------------
Engineers a comprehensive set of technical indicators and
market microstructure features for use in all models.
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# MOMENTUM INDICATORS
# ─────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Relative Strength Index — overbought (>70) / oversold (<30) signal."""
    df = df.copy()
    delta  = df["price"].diff()
    gain   = delta.clip(lower=0).rolling(window).mean()
    loss   = (-delta.clip(upper=0)).rolling(window).mean()
    rs     = gain / (loss + 1e-9)
    df[f"rsi_{window}"] = 100 - (100 / (1 + rs))
    return df


def add_macd(df: pd.DataFrame,
              fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD — trend-following momentum indicator."""
    df      = df.copy()
    ema_fast = df["price"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["price"].ewm(span=slow, adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    df["macd"]          = macd_line
    df["macd_signal"]   = signal_line
    df["macd_histogram"] = macd_line - signal_line
    return df


def add_moving_averages(df: pd.DataFrame,
                         windows: list = [5, 10, 21, 50, 200]) -> pd.DataFrame:
    """Simple and exponential moving averages."""
    df = df.copy()
    for w in windows:
        df[f"sma_{w}"]  = df["price"].rolling(w).mean()
        df[f"ema_{w}"]  = df["price"].ewm(span=w, adjust=False).mean()
        df[f"price_vs_sma_{w}"] = (df["price"] - df[f"sma_{w}"]) / df[f"sma_{w}"]
    return df


# ─────────────────────────────────────────────
# VOLATILITY INDICATORS
# ─────────────────────────────────────────────

def add_bollinger_bands(df: pd.DataFrame, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands — volatility-based price channels."""
    df   = df.copy()
    sma  = df["price"].rolling(window).mean()
    std  = df["price"].rolling(window).std()
    df["bb_upper"] = sma + n_std * std
    df["bb_lower"] = sma - n_std * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / sma
    df["bb_position"] = (df["price"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
    return df


def add_rolling_volatility(df: pd.DataFrame,
                            windows: list = [5, 10, 21, 63]) -> pd.DataFrame:
    """Annualised realised volatility over multiple windows."""
    df = df.copy()
    for w in windows:
        df[f"vol_{w}d"] = df["log_return"].rolling(w).std() * np.sqrt(252)
    df["vol_ratio"] = df["vol_5d"] / (df["vol_21d"] + 1e-9)  # Short vs long vol
    return df


def add_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Average True Range — measures daily price volatility."""
    df   = df.copy()
    high = df["high"] if "high" in df.columns else df["price"]
    low  = df["low"]  if "low"  in df.columns else df["price"]
    tr   = pd.concat([
        high - low,
        (high - df["price"].shift(1)).abs(),
        (low  - df["price"].shift(1)).abs()
    ], axis=1).max(axis=1)
    df[f"atr_{window}"] = tr.rolling(window).mean()
    return df


# ─────────────────────────────────────────────
# RISK / TAIL INDICATORS
# ─────────────────────────────────────────────

def add_drawdown(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Rolling maximum drawdown from peak."""
    df           = df.copy()
    rolling_max  = df["price"].rolling(window, min_periods=1).max()
    df["drawdown"] = (df["price"] - rolling_max) / rolling_max
    df["in_drawdown"] = (df["drawdown"] < -0.05).astype(int)
    return df


def add_return_distribution_features(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Rolling skewness and kurtosis of returns — tail risk indicators."""
    df = df.copy()
    df["skewness"] = df["log_return"].rolling(window).skew()
    df["kurtosis"] = df["log_return"].rolling(window).kurt()
    return df


def add_volume_features(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Volume-based anomaly features."""
    df = df.copy()
    if "volume" not in df.columns:
        return df
    vol_mean      = df["volume"].rolling(window).mean()
    vol_std       = df["volume"].rolling(window).std()
    df["vol_zscore"]    = (df["volume"] - vol_mean) / (vol_std + 1e-9)
    df["high_volume"]   = (df["vol_zscore"] > 2).astype(int)
    return df


# ─────────────────────────────────────────────
# REGIME FEATURES
# ─────────────────────────────────────────────

def add_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple bull/bear regime flag:
    Bull = price above 200-day SMA
    Bear = price below 200-day SMA
    """
    df = df.copy()
    if "sma_200" not in df.columns:
        df["sma_200"] = df["price"].rolling(200).mean()
    df["bull_market"] = (df["price"] > df["sma_200"]).astype(int)
    return df


def add_crash_proximity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Days since last >5% single-day drop and >20% peak-to-trough crash.
    Markets tend to crash again soon after a crash.
    """
    df = df.copy()
    large_drop = df["simple_return"] < -0.05
    df["days_since_large_drop"] = (
        large_drop.cumsum() - large_drop.cumsum().where(large_drop).ffill().fillna(0)
    )
    return df


# ─────────────────────────────────────────────
# MASTER FUNCTION
# ─────────────────────────────────────────────

def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature engineering pipeline."""
    df = add_rsi(df, 14)
    df = add_rsi(df, 7)
    df = add_macd(df)
    df = add_moving_averages(df, [5, 10, 21, 50, 200])
    df = add_bollinger_bands(df)
    df = add_rolling_volatility(df, [5, 10, 21, 63])
    df = add_atr(df)
    df = add_drawdown(df)
    df = add_return_distribution_features(df)
    df = add_volume_features(df)
    df = add_market_regime(df)
    df = add_crash_proximity(df)
    df = df.dropna()

    print(f"✅ Feature engineering complete: {df.shape[1]} features, {df.shape[0]} rows")
    return df


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
    from src.data.fetch_data import load_sp500
    from src.data.preprocess import full_preprocess_pipeline

    df_raw       = load_sp500()
    df_processed = full_preprocess_pipeline(df_raw)
    df_featured  = build_all_features(df_processed)

    print(f"\nAll features: {list(df_featured.columns)}")
    print(df_featured.tail())
