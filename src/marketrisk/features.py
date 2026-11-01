from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL = np.sqrt(252)


def _rsi(price: pd.Series, window: int = 14) -> pd.Series:
    delta = price.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking, scale-free features. Row t uses data up to and including day t only.

    Expects columns: close, volume (optional), vix (optional).
    """
    p = df["close"]
    r = np.log(p).diff()
    f = pd.DataFrame(index=df.index)

    for w in (1, 5, 21, 63):
        f[f"ret_{w}d"] = p.pct_change(w)
    for w in (5, 21, 63):
        f[f"vol_{w}d"] = r.rolling(w).std() * ANNUAL
    f["vol_ratio_5_63"] = f["vol_5d"] / f["vol_63d"]
    f["drawdown_252d"] = p / p.rolling(252, min_periods=21).max() - 1
    for w in (50, 200):
        f[f"dist_sma_{w}"] = p / p.rolling(w).mean() - 1
    f["rsi_14"] = _rsi(p)
    f["skew_63d"] = r.rolling(63).skew()
    f["kurt_63d"] = r.rolling(63).kurt()
    big_drop = (p.pct_change() < -0.03).astype(int)
    f["big_drops_63d"] = big_drop.rolling(63).sum()

    if "volume" in df and df["volume"].gt(0).all():
        lv = np.log(df["volume"])
        f["volume_z_63d"] = (lv - lv.rolling(63).mean()) / lv.rolling(63).std()

    if "vix" in df:
        v = df["vix"]
        f["vix"] = v
        f["vix_chg_5d"] = v.pct_change(5)
        f["vix_z_252d"] = (v - v.rolling(252).mean()) / v.rolling(252).std()
        f["vix_minus_rv21"] = v / 100 - f["vol_21d"]
    return f
