from __future__ import annotations

import numpy as np
import pandas as pd


def run(returns: pd.Series, invested: pd.Series, cost_bps: float = 5.0, cash_rate: pd.Series | float = 0.0) -> pd.DataFrame:
    """Daily strategy returns. `invested` decided at day t's close applies to day t+1's return."""
    w = invested.astype(float).shift(1).fillna(1.0)
    turnover = w.diff().abs().fillna(0.0)
    cash = cash_rate if isinstance(cash_rate, pd.Series) else pd.Series(cash_rate, index=returns.index)
    strat = w * returns + (1 - w) * cash - turnover * cost_bps / 1e4
    return pd.DataFrame({"weight": w, "strategy": strat, "buy_hold": returns})


def summary(r: pd.Series, cash: pd.Series | None = None) -> dict:
    r = r.dropna()
    excess = r - (cash.reindex(r.index).fillna(0.0) if cash is not None else 0.0)
    wealth = (1 + r).cumprod()
    years = r.size / 252
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    dd = (wealth / wealth.cummax() - 1).min()
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": float(excess.mean() / excess.std() * np.sqrt(252)),
            "max_drawdown": float(dd), "calmar": float(cagr / abs(dd)) if dd < 0 else float("nan")}
