from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def alert_stats(y, score, alert_rate: float) -> dict:
    """Flag the top `alert_rate` share of days by score; how good are those alerts?"""
    y = np.asarray(y, float)
    s = np.asarray(score, float)
    cut = np.quantile(s, 1 - alert_rate)
    alert = s >= cut
    tp = (alert & (y == 1)).sum()
    return {
        "alert_rate": float(alert.mean()),
        "precision": float(tp / max(alert.sum(), 1)),
        "recall": float(tp / max((y == 1).sum(), 1)),
        "lift": float(tp / max(alert.sum(), 1) / max(y.mean(), 1e-12)),
    }


def score_all(y, prob) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(prob, float)
    out = {"base_rate": float(y.mean()), "pr_auc": float(average_precision_score(y, p)),
           "brier": float(brier_score_loss(y, p)), "brier_climatology": float(brier_score_loss(y, np.full_like(p, y.mean())))}
    out["roc_auc"] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")
    out["brier_skill"] = 1 - out["brier"] / out["brier_climatology"]
    return out
