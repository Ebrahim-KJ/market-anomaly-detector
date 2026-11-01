import numpy as np
import pandas as pd
import pytest

from marketrisk.backtest import run
from marketrisk.evaluate import alert_stats
from marketrisk.features import build_features
from marketrisk.labels import drawdown_label, forward_drawdown
from marketrisk.validation import walk_forward_years


def _market(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, n)))
    vix = 15 + 5 * np.abs(rng.normal(size=n)).cumsum() / np.arange(1, n + 1) + rng.normal(0, 1, n).clip(-3)
    return pd.DataFrame({"close": close, "volume": rng.integers(1e6, 2e6, n).astype(float), "vix": vix}, index=idx)


def test_features_never_see_the_future():
    df = _market()
    base = build_features(df)
    cut = 900
    shocked = df.copy()
    shocked.iloc[cut + 1:] *= 3.0
    after = build_features(shocked)
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], after.iloc[:cut + 1])


def test_forward_drawdown_by_hand():
    p = pd.Series([100, 98, 105, 90, 95, 99.0])
    dd = forward_drawdown(p, horizon=2)
    assert dd.iloc[0] == pytest.approx(-0.02)
    assert dd.iloc[1] == pytest.approx(90 / 98 - 1)
    assert dd.iloc[2] == pytest.approx(90 / 105 - 1)
    assert dd.iloc[-2:].isna().all()
    lab = drawdown_label(p, horizon=2, threshold=-0.07)
    assert lab.tolist()[:4] == [0.0, 1.0, 1.0, 0.0]


def test_walk_forward_purges_label_overlap():
    idx = pd.bdate_range("2000-01-03", "2009-12-31")
    folds = walk_forward_years(idx, 2005, horizon=21)
    assert [f.test_year for f in folds] == list(range(2005, 2010))
    for f in folds:
        assert f.train_idx.max() + 21 < f.test_idx.min()
        assert (idx[f.test_idx].year == f.test_year).all()
    assert folds[1].train_idx.size > folds[0].train_idx.size


def test_backtest_uses_yesterdays_decision_and_charges_costs():
    idx = pd.bdate_range("2020-01-01", periods=4)
    ret = pd.Series([0.01, -0.05, 0.02, 0.01], index=idx)
    invested = pd.Series([1, 0, 0, 1], index=idx)
    out = run(ret, invested, cost_bps=10)
    assert out.weight.tolist() == [1, 1, 0, 0]
    assert out.strategy.iloc[1] == pytest.approx(-0.05)
    assert out.strategy.iloc[2] == pytest.approx(-0.001)


def test_alert_stats():
    y = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 1])
    s = np.array([.1, .2, .1, .9, .8, .3, .2, .1, .7, .2])
    a = alert_stats(y, s, 0.3)
    assert a["precision"] == pytest.approx(2 / 3)
    assert a["recall"] == pytest.approx(2 / 3)
    assert a["lift"] == pytest.approx((2 / 3) / 0.3)
