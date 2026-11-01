from __future__ import annotations

import numpy as np
import pandas as pd


def forward_drawdown(price: pd.Series, horizon: int = 21) -> pd.Series:
    """Worst close over the next `horizon` days relative to today's close.

    NaN for the last `horizon` days, where the window isn't complete.
    """
    p = price.to_numpy(float)
    out = np.full(p.size, np.nan)
    for i in range(p.size - horizon):
        out[i] = p[i + 1:i + 1 + horizon].min() / p[i] - 1
    return pd.Series(out, index=price.index, name=f"fwd_dd_{horizon}")


def drawdown_label(price: pd.Series, horizon: int = 21, threshold: float = -0.07) -> pd.Series:
    """1 if the index falls more than `threshold` below today's close within `horizon` days."""
    dd = forward_drawdown(price, horizon)
    return (dd <= threshold).astype(float).where(dd.notna())
