"""
fetch_data.py
-------------
Fetches historical OHLCV market data using yfinance.
Downloads S&P 500, VIX, and a basket of major equities
for training and backtesting.
"""

import os
import pandas as pd
import yfinance as yf
from datetime import datetime

RAW_DIR = os.path.join(os.path.dirname(__file__), "../../data/raw")

# Tickers to download
TICKERS = {
    "sp500":  "^GSPC",   # S&P 500 Index
    "vix":    "^VIX",    # CBOE Volatility Index
    "nasdaq": "^IXIC",   # NASDAQ Composite
    "apple":  "AAPL",
    "google": "GOOGL",
    "amazon": "AMZN",
}

START_DATE = "2000-01-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")


def fetch_ticker(symbol: str, name: str) -> pd.DataFrame:
    """Download OHLCV data for a single ticker."""
    print(f"  ⬇️  Fetching {name} ({symbol})...")
    df = yf.download(symbol, start=START_DATE, end=END_DATE, progress=False)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df.index.name = "date"
    return df


def fetch_all():
    """Download all tickers and save to data/raw/."""
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"📥 Fetching market data ({START_DATE} → {END_DATE})...\n")

    dfs = {}
    for name, symbol in TICKERS.items():
        path = os.path.join(RAW_DIR, f"{name}.csv")
        if os.path.exists(path):
            print(f"  ✅ {name} already downloaded — skipping.")
            dfs[name] = pd.read_csv(path, index_col="date", parse_dates=True)
            continue
        df = fetch_ticker(symbol, name)
        df.to_csv(path)
        dfs[name] = df
        print(f"     Saved {len(df)} rows → {path}")

    print(f"\n✅ All data saved to {RAW_DIR}/")
    return dfs


def load_sp500() -> pd.DataFrame:
    """Load S&P 500 data (main dataset for modelling)."""
    path = os.path.join(RAW_DIR, "sp500.csv")
    if not os.path.exists(path):
        fetch_all()
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    print(f"✅ Loaded S&P 500: {len(df)} trading days")
    return df


def load_vix() -> pd.DataFrame:
    """Load VIX data."""
    path = os.path.join(RAW_DIR, "vix.csv")
    if not os.path.exists(path):
        fetch_all()
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df


if __name__ == "__main__":
    fetch_all()
    df = load_sp500()
    print(df.tail())
