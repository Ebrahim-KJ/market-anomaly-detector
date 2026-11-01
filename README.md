# Market Drawdown Early Warning: an honest test

**Question:** can a machine-learning model warn of S&P 500 drawdowns better than simply watching the VIX?

**Answer, from 26 years of out-of-sample testing (2000 to 2025): no.** A 19-feature logistic regression and a gradient-boosted model both rank risky days worse than the VIX level alone. The same model evaluated with ordinary shuffled cross-validation looks more than twice as good, which is the trap most market-prediction projects fall into.

![Warning skill](figures/warning_skill.png)

## Setup

- **Target:** the index falls 7% or more below today's close at some point in the next 21 trading days. That happens on 11.3% of test days. (Rerun at −10%, 5.2% of days: same conclusions.)
- **Features (19):** returns over 1 to 63 days, realized volatility at 5, 21 and 63 days, drawdown from the 52-week high, distance from the 50- and 200-day moving averages, RSI, rolling skew and kurtosis, count of 3% down days, VIX level, change, z-score, and VIX minus realized volatility. All are ratios or returns, so a model trained on 1995 prices can still read 2024 prices. A test proves that no feature uses data after the day it describes.
- **Validation:** expanding window. Each January the models are retrained on all data from 1991 (the first year with a full set of features) and tested on that calendar year. Training data stops 21 trading days before each test year, because the label for any day looks 21 days ahead; without that gap, the last training labels would contain test-period prices.
- **Data:** daily S&P 500 (the SPY ETF from February 1993, so prices are what an investor could actually trade), total-return index and T-bill returns from [us-market-data](https://github.com/SteelCerberus/us-market-data); CBOE VIX from [finance-vix](https://github.com/datasets/finance-vix). 1990 to December 2025.

## Results

Out-of-sample, 6,510 trading days, 2000 to 2025:

| Warning signal | PR AUC | ROC AUC | Precision when warning on 15% of days | Lift over base rate |
|---|---|---|---|---|
| VIX level | **0.265** | 0.722 | 22.6% | 2.0× |
| 21-day realized volatility | 0.254 | 0.729 | 25.7% | 2.3× |
| Logistic regression, 19 features | 0.213 | 0.623 | 24.1% | 2.1× |
| LightGBM, 19 features | 0.193 | 0.675 | 23.3% | 2.1× |
| *LightGBM, shuffled 5-fold CV* | *0.486* | *0.886* | | |

Days within a year are strongly dependent, so uncertainty comes from resampling whole years (1,000 block-bootstrap draws). The logistic model's PR AUC is 0.045 below the VIX (95% CI −0.100 to +0.014); it beats the VIX in 10 of 19 years with any 7% fall. There is no evidence that the extra features help.

The models' probabilities are also slightly worse than simply predicting the long-run base rate every day (Brier skill −0.01): the share of risky days shifts from decade to decade, and a model fit on the past carries the wrong baseline forward.

**Why shuffled cross-validation is so misleading here.** Neighbouring days share almost the same 21-day future, so their labels are near-copies. Shuffling puts near-copies of each test day into training, and the model scores well by recognizing the period rather than predicting it. The original version of this repo used that kind of evaluation.

## Does any of it make money?

Each signal moves the portfolio to T-bills when it fires (threshold set from that year's training data so it warns on about 15% of days), with 5 bp cost per switch:

![Equity curves](figures/equity_curves.png)

| Strategy, 2000 to 2025 | Annual return | Volatility | Sharpe (vs T-bills) | Worst drawdown | Time invested |
|---|---|---|---|---|---|
| Buy and hold | **8.0%** | 19.4% | 0.40 | −55% | 100% |
| Volatility targeting (scale to 15% vol) | 7.3% | 13.3% | **0.45** | −44% | 87% |
| Cash when realized vol is high | 6.3% | 12.8% | 0.40 | −46% | 81% |
| Cash when VIX is high | 5.6% | 12.3% | 0.35 | **−38%** | 82% |
| Cash when the logistic model warns | 4.8% | 14.2% | 0.27 | −48% | 85% |
| Cash when LightGBM warns | 3.7% | 14.5% | 0.20 | −49% | 83% |

Going to cash on warnings cuts the worst drawdown but costs more return than it saves, because the market often rebounds while the signal is still on. The only overlay that improves risk-adjusted return is the simplest: hold less stock when recent volatility is high.

![Warning timeline](figures/warning_timeline.png)

## What this shows

1. **Evaluation design matters more than model choice.** The gap between shuffled and walk-forward evaluation (0.49 vs 0.19) is larger than the gap between any two models.
2. **Strong baselines first.** The VIX already prices the market's own forecast of volatility; beating it with public price data is a high bar.
3. **Skill at ranking days is not the same as a profitable rule.** Even the best warning signal loses return once it is turned into trades.

## Reproduce

```bash
pip install -e ".[dev]"
pytest                                   # 5 tests, including the no-look-ahead check
python experiments/run_walkforward.py    # ~15 s; downloads data, writes results/ and figures/
```

```
src/marketrisk/
  data.py         download and align prices, total return, T-bills, VIX
  features.py     backward-looking, scale-free features
  labels.py       forward drawdown target
  validation.py   yearly walk-forward folds with a 21-day gap; shuffled folds for comparison
  evaluate.py     PR/ROC AUC, Brier skill, alert precision and lift
  backtest.py     next-day execution, switching costs, T-bill cash leg
experiments/run_walkforward.py
results/walkforward.json   every number above, for both thresholds
```
