"""Can a model warn of S&P 500 drawdowns better than the VIX alone? Walk-forward, 2000 to 2025."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib.ticker import PercentFormatter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marketrisk import backtest
from marketrisk.data import load
from marketrisk.evaluate import alert_stats, score_all
from marketrisk.features import build_features
from marketrisk.labels import drawdown_label
from marketrisk.plotting import AQUA, BLUE, INK_2, MUTED, ORANGE, VIOLET, save, style
from marketrisk.validation import leaky_shuffled_folds, walk_forward_years

OUT = Path(__file__).resolve().parents[1] / "results"
HORIZON, FIRST_TEST = 21, 2000
ALERT_RATE = 0.15
SEED = 0


def models():
    return {
        "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=200,
                                           subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                                           random_state=SEED, verbose=-1),
    }


def walk_forward(X, y, folds):
    """Out-of-sample scores plus a per-fold alert threshold set from that fold's training scores."""
    out = {name: pd.Series(np.nan, index=X.index) for name in models()}
    thresh = {name: pd.Series(np.nan, index=X.index) for name in models()}
    for f in folds:
        tr = f.train_idx[y.iloc[f.train_idx].notna().to_numpy()]
        for name, make in models().items():
            m = make().fit(X.iloc[tr], y.iloc[tr])
            out[name].iloc[f.test_idx] = m.predict_proba(X.iloc[f.test_idx])[:, 1]
            thresh[name].iloc[f.test_idx] = np.quantile(m.predict_proba(X.iloc[tr])[:, 1], 1 - ALERT_RATE)
    for col in ("vix", "vol_21d"):
        s = X[col]
        out[f"{col} alone"] = s.copy()
        th = pd.Series(np.nan, index=X.index)
        for f in folds:
            th.iloc[f.test_idx] = np.quantile(s.iloc[f.train_idx], 1 - ALERT_RATE)
        thresh[f"{col} alone"] = th
    return out, thresh


def run(threshold: float) -> dict:
    df = load()
    X = build_features(df.drop(columns=["ret", "cash_ret"])).dropna()
    df = df.loc[X.index]
    y = drawdown_label(df["close"], HORIZON, threshold)

    folds = walk_forward_years(X.index, FIRST_TEST, HORIZON)
    scores, thresh = walk_forward(X, y, folds)
    test = X.index[X.index.year >= FIRST_TEST]
    eval_mask = y.loc[test].notna()
    ev = test[eval_mask.to_numpy()]

    res = {"threshold": threshold, "horizon": HORIZON, "n_test_days": int(len(ev)),
           "base_rate_test": float(y.loc[ev].mean()), "metrics": {}, "by_year": {}}
    for name, s in scores.items():
        prob = s.loc[ev] if name in models() else None
        m = score_all(y.loc[ev], prob) if prob is not None else {}
        ranking = s.loc[ev].rank(pct=True)
        if prob is None:
            m = {"pr_auc": score_all(y.loc[ev], ranking)["pr_auc"], "roc_auc": score_all(y.loc[ev], ranking)["roc_auc"]}
        m |= {f"alert_{int(ALERT_RATE*100)}": alert_stats(y.loc[ev], s.loc[ev], ALERT_RATE)}
        res["metrics"][name] = m

    # block bootstrap by calendar year: days within a year are far from independent
    from sklearn.metrics import average_precision_score
    years = np.array(ev.year)
    uniq = np.unique(years)
    rng = np.random.default_rng(SEED)
    yv = y.loc[ev].to_numpy()
    sv = {n: scores[n].loc[ev].rank(pct=True).to_numpy() for n in scores}
    diffs = {n: [] for n in ("Logistic", "LightGBM", "vol_21d alone")}
    for _ in range(1000):
        pick = rng.choice(uniq, uniq.size, replace=True)
        idx = np.concatenate([np.flatnonzero(years == yr) for yr in pick])
        if yv[idx].sum() == 0:
            continue
        base = average_precision_score(yv[idx], sv["vix alone"][idx])
        for n in diffs:
            diffs[n].append(average_precision_score(yv[idx], sv[n][idx]) - base)
    res["vs_vix_pr_auc"] = {n: {"diff": float(np.mean(d)), "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                                "share_below_zero": float(np.mean(np.array(d) < 0))} for n, d in diffs.items()}

    # how much shuffled cross-validation flatters the same model
    train_all = X.index[y.notna().to_numpy()]
    Xa, ya = X.loc[train_all], y.loc[train_all]
    leaky = np.zeros(len(ya))
    for tr, te in leaky_shuffled_folds(len(ya), 5, SEED):
        leaky[te] = models()["LightGBM"]().fit(Xa.iloc[tr], ya.iloc[tr]).predict_proba(Xa.iloc[te])[:, 1]
    res["leaky_shuffled_cv"] = score_all(ya, leaky)

    # backtest: cash when the score is above that fold's threshold, decided at the close
    test_df = df.loc[test]
    strategies = {"Buy and hold": pd.Series(1.0, index=test)}
    for name in scores:
        strategies[name] = (scores[name].loc[test] < thresh[name].loc[test]).astype(float)
    vt = (0.15 / X["vol_21d"].loc[test]).clip(upper=1.0)
    strategies["Volatility targeting (15%)"] = vt
    bt = {}
    curves = {}
    for name, w in strategies.items():
        r = backtest.run(test_df["ret"], w, cost_bps=5, cash_rate=test_df["cash_ret"])
        bt[name] = backtest.summary(r["strategy"], test_df["cash_ret"]) | {"time_invested": float(r.weight.mean()),
                                                     "trades_per_year": float(r.weight.diff().abs().gt(0).sum() / (len(r) / 252))}
        curves[name] = (1 + r["strategy"]).cumprod()
    res["backtest"] = bt

    for name in ("Logistic", "LightGBM", "vix alone"):
        yr = []
        for year, idx in pd.Series(ev, index=ev).groupby(ev.year):
            yy = y.loc[idx]
            if 0 < yy.mean() < 1:
                yr.append({"year": int(year), "base_rate": float(yy.mean()),
                           "pr_auc": score_all(yy, scores[name].loc[idx].rank(pct=True))["pr_auc"]})
        res["by_year"][name] = yr

    if threshold == -0.07:
        plot_lift(res)
        plot_equity(curves, df.loc[test])
        plot_timeline(df.loc[test], y.loc[test], scores["Logistic"].loc[test], thresh["Logistic"].loc[test])
    return res


def plot_lift(res):
    style()
    names = ["vol_21d alone", "vix alone", "Logistic", "LightGBM"]
    labels = ["21-day realized volatility", "VIX level", "Logistic regression (19 features)", "LightGBM (19 features)"]
    vals = [res["metrics"][n]["pr_auc"] for n in names]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=[MUTED, MUTED, BLUE, BLUE], height=0.55)
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=9, color=INK_2)
    leaky = res["leaky_shuffled_cv"]["pr_auc"]
    ax.axvline(res["base_rate_test"], color=INK_2, lw=0.8)
    ax.text(res["base_rate_test"] + 0.004, -0.55, "no skill", fontsize=8, color=INK_2)
    ax.axvline(leaky, color=ORANGE, lw=1.5)
    ax.text(leaky - 0.006, len(names) - 1, f"Same LightGBM scored\nwith shuffled CV: {leaky:.2f}", ha="right", va="center", fontsize=9, color=ORANGE)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(leaky, max(vals)) * 1.12)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Precision-recall AUC, out of sample 2000 to 2025")
    ax.set_title("Out of sample, 19 features lose to the VIX alone", pad=22)
    ax.text(0, 1.03, "Warning target: S&P 500 falls 7% or more within the next 21 trading days",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    save(fig, "warning_skill.png")


def plot_equity(curves, df):
    style()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    show = [("Buy and hold", MUTED, 1.5), ("vix alone", VIOLET, 1.8), ("Logistic", BLUE, 2),
            ("Volatility targeting (15%)", AQUA, 1.8)]
    labels = {"vix alone": "Cash when VIX is high", "Logistic": "Cash when the model warns"}
    for name, color, lw in show:
        c = curves[name]
        ax.plot(c.index, c.values, color=color, lw=lw, label=labels.get(name, name))
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8], ["$0.50", "$1", "$2", "$4", "$8"])
    ax.minorticks_off()
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title("Going to cash on warnings cuts drawdowns but costs return", pad=22)
    ax.text(0, 1.03, "Total return, 5 bp per switch, cash earns T-bills; 2000 to 2025",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.legend(loc="upper left")
    save(fig, "equity_curves.png")


def plot_timeline(df, y, score, th):
    style()
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    ax.plot(df.index, df["close"], color=INK_2, lw=1)
    alert = (score >= th)
    ax.fill_between(df.index, df["close"].min() * 0.9, df["close"].max() * 1.1, where=alert.to_numpy(),
                    color=ORANGE, alpha=0.18, lw=0, label="Model warning on")
    hit = y == 1
    ax.scatter(df.index[hit.to_numpy()], df["close"][hit.to_numpy()], s=2, color=BLUE, label="Day before a 7% fall")
    ax.set_yscale("log")
    ax.set_ylim(df["close"].min() * 0.9, df["close"].max() * 1.1)
    ax.set_yticks([200, 400, 800, 1600], ["200", "400", "800", "1,600"])
    ax.minorticks_off()
    ax.set_ylabel("S&P 500 / SPY price (log)")
    ax.set_title("Warnings cluster in turbulent years, and so do the falls", pad=22)
    ax.text(0, 1.03, "Logistic model, out of sample", transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.legend(loc="upper left", markerscale=4)
    save(fig, "warning_timeline.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    allres = {str(th): run(th) for th in (-0.07, -0.10)}
    (OUT / "walkforward.json").write_text(json.dumps(allres, indent=2, default=float))
    for th, r in allres.items():
        print(f"== threshold {th}: test days {r['n_test_days']}, base rate {r['base_rate_test']:.3f}")
        for name, m in r["metrics"].items():
            a = m[f"alert_{int(ALERT_RATE*100)}"]
            print(f"  {name:<14} PR-AUC {m['pr_auc']:.3f} ROC {m['roc_auc']:.3f} "
                  f"BSS {m.get('brier_skill', float('nan')):+.3f}  alerts: prec {a['precision']:.3f} rec {a['recall']:.3f} lift {a['lift']:.2f}")
        print("  vs VIX (PR-AUC, year-block bootstrap):", {k: (round(v['diff'], 3), [round(x, 3) for x in v['ci']]) for k, v in r["vs_vix_pr_auc"].items()})
        print("  leaky shuffled CV LightGBM:", {k: round(v, 3) for k, v in r["leaky_shuffled_cv"].items()})
        for name, b in r["backtest"].items():
            print(f"  {name:<28} CAGR {b['cagr']:.3%} vol {b['vol']:.3f} Sharpe {b['sharpe']:.2f} MDD {b['max_drawdown']:.3f} "
                  f"invested {b['time_invested']:.2f} trades/yr {b['trades_per_year']:.1f}")
