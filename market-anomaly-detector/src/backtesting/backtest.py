"""
backtest.py
-----------
Backtests the model's risk signal against a buy-and-hold benchmark.
When the model flags high risk, the strategy moves to cash.
When the model flags low risk, the strategy is invested.

Reports: Cumulative Returns, Sharpe Ratio, Max Drawdown, Win Rate.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.data.fetch_data import load_sp500
from src.data.preprocess import full_preprocess_pipeline, split_by_date
from src.features.technical_indicators import build_all_features

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../../models")
PLOTS_DIR  = os.path.join(os.path.dirname(__file__), "../../plots")
RISK_FREE  = 0.04 / 252   # Daily risk-free rate (~4% annualised)


def load_model_and_features():
    model         = joblib.load(os.path.join(MODELS_DIR, "xgboost.joblib"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "xgb_feature_names.joblib"))
    return model, feature_names


def generate_signal(model, df: pd.DataFrame, feature_names: list,
                    threshold: float = 0.4) -> pd.Series:
    """
    Generate daily risk signal.
    Returns 0 (go to cash) when predicted risk prob > threshold,
    Returns 1 (stay invested) otherwise.
    """
    available = [f for f in feature_names if f in df.columns]
    X         = df[available]
    probs     = model.predict_proba(X)[:, 1]
    signal    = (probs < threshold).astype(int)   # 1 = invested, 0 = cash
    return pd.Series(signal, index=df.index, name="signal")


def compute_strategy_returns(df: pd.DataFrame, signal: pd.Series) -> pd.DataFrame:
    """
    Apply signal to daily returns.
    Signal is lagged by 1 day to avoid look-ahead bias.
    """
    results = df[["simple_return", "price"]].copy()
    results["signal"]           = signal.shift(1).fillna(1)
    results["strategy_return"]  = results["simple_return"] * results["signal"]
    results["bh_cumulative"]    = (1 + results["simple_return"]).cumprod()
    results["strat_cumulative"] = (1 + results["strategy_return"]).cumprod()
    return results


def compute_metrics(returns: pd.Series, label: str = "Strategy") -> dict:
    """Compute key performance metrics."""
    total_return  = (1 + returns).prod() - 1
    ann_return    = (1 + returns).prod() ** (252 / len(returns)) - 1
    ann_vol       = returns.std() * np.sqrt(252)
    sharpe        = (returns.mean() - RISK_FREE) / (returns.std() + 1e-9) * np.sqrt(252)
    cum           = (1 + returns).cumprod()
    rolling_max   = cum.cummax()
    drawdown      = (cum - rolling_max) / rolling_max
    max_drawdown  = drawdown.min()
    win_rate      = (returns > 0).mean()

    metrics = {
        "Label":          label,
        "Total Return":   f"{total_return:.1%}",
        "Ann. Return":    f"{ann_return:.1%}",
        "Ann. Volatility":f"{ann_vol:.1%}",
        "Sharpe Ratio":   f"{sharpe:.2f}",
        "Max Drawdown":   f"{max_drawdown:.1%}",
        "Win Rate":       f"{win_rate:.1%}",
    }
    return metrics


def plot_backtest(results: pd.DataFrame, metrics_strat: dict, metrics_bh: dict):
    """Plot equity curve and drawdown comparison."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("Backtest: Model Risk Signal vs Buy & Hold", fontsize=14, fontweight="bold")

    # Equity curve
    axes[0].plot(results.index, results["strat_cumulative"],
                 color="steelblue", linewidth=1.2, label="Model Strategy")
    axes[0].plot(results.index, results["bh_cumulative"],
                 color="darkorange", linewidth=1.2, label="Buy & Hold (S&P 500)")

    # Shade cash periods
    cash_mask = results["signal"] == 0
    for i in range(len(results)):
        if cash_mask.iloc[i]:
            axes[0].axvspan(results.index[i], results.index[min(i+1, len(results)-1)],
                            alpha=0.04, color="red")

    axes[0].set_ylabel("Portfolio Value (Starting = 1.0)")
    axes[0].legend()
    axes[0].set_title(
        f"Strategy: Return={metrics_strat['Total Return']}  "
        f"Sharpe={metrics_strat['Sharpe Ratio']}  "
        f"MaxDD={metrics_strat['Max Drawdown']}  |  "
        f"B&H: Return={metrics_bh['Total Return']}  "
        f"Sharpe={metrics_bh['Sharpe Ratio']}"
    )

    # Drawdown
    cum_strat = results["strat_cumulative"]
    drawdown  = (cum_strat - cum_strat.cummax()) / cum_strat.cummax()
    axes[1].fill_between(results.index, drawdown, 0, color="red", alpha=0.4)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_title("Strategy Drawdown")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "backtest_equity_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


def run_backtest():
    """Full backtesting pipeline."""
    print("📥 Loading data and model...")
    df_raw       = load_sp500()
    df_processed = full_preprocess_pipeline(df_raw)
    df_featured  = build_all_features(df_processed)
    model, feature_names = load_model_and_features()

    # Use test period only (no data leakage)
    _, _, test = split_by_date(df_featured)
    print(f"📅 Backtesting on: {test.index[0].date()} → {test.index[-1].date()}")

    signal  = generate_signal(model, test, feature_names, threshold=0.4)
    results = compute_strategy_returns(test, signal)

    metrics_strat = compute_metrics(results["strategy_return"], "Model Strategy")
    metrics_bh    = compute_metrics(results["simple_return"],   "Buy & Hold")

    print("\n" + "="*55)
    print(f"  {'METRIC':<20} {'STRATEGY':>15} {'BUY & HOLD':>15}")
    print("="*55)
    for k in metrics_strat:
        if k == "Label":
            continue
        print(f"  {k:<20} {metrics_strat[k]:>15} {metrics_bh[k]:>15}")
    print("="*55)

    n_cash = (results["signal"] == 0).sum()
    print(f"\n  Days in cash: {n_cash} / {len(results)} ({n_cash/len(results):.1%})")

    plot_backtest(results, metrics_strat, metrics_bh)
    print("\n✅ Backtest complete.")


if __name__ == "__main__":
    run_backtest()
