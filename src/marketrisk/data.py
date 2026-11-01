from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SOURCES = {
    "us_market_data.csv": "https://raw.githubusercontent.com/SteelCerberus/us-market-data/main/data/us_market_data.csv",
    "vix_daily.csv": "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv",
}


def _fetch(name: str) -> Path:
    path = DATA_DIR / name
    if not path.exists():
        import requests

        DATA_DIR.mkdir(exist_ok=True)
        r = requests.get(SOURCES[name], timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load(start: str = "1990-01-02", end: str = "2025-12-19") -> pd.DataFrame:
    """Daily S&P 500 (SPY from Feb 1993), total-return index, T-bill return and VIX close."""
    m = pd.read_csv(_fetch("us_market_data.csv"), parse_dates=["Date"], index_col="Date")
    v = pd.read_csv(_fetch("vix_daily.csv"), parse_dates=["DATE"], index_col="DATE")
    df = pd.DataFrame({
        "close": m["Close"],
        "total_return_index": m["Adjusted Close"],
        "cash_index": m["Risk Free Return"],
    }).join(v["CLOSE"].rename("vix"), how="inner")
    df = df.loc[start:end].dropna()
    df["ret"] = df["total_return_index"].pct_change()
    df["cash_ret"] = df["cash_index"].pct_change()
    return df.dropna()
