# When Does Your Risk Model Lie?

A 99% VaR promises that only 1 day in 100 will be worse. This project checks how often that really happens, in calm and stressed markets, for three models.

Work in progress for the AI in Finance hackathon. Done: data, models, evaluation. To come: a test on simulated markets and a Streamlit app.

## Models

| Model | VaR for day t |
|---|---|
| A. Historical (baseline) | Quantile of the previous 500 returns |
| B. GARCH(1,1) | Mean plus forecast volatility times a quantile of past standardised residuals |
| C. HMM + GARCH | As B, using past residuals from the regime predicted for day t (2-state Gaussian HMM) |

One-day VaR at 95% and 99%. First forecast after 500 days, parameters re-estimated every 21 days on all past returns. No forecast uses data from day t or later, and the tests check it. The HMM regime comes from a hand-written forward filter, because `predict_proba` in hmmlearn also uses future observations.

## Results so far

5,062 forecast days, 14 November 2006 to 30 December 2026. Stress means the previous day's VIX was 25 or more. The promised exceedance rate is 1%.

| 99% VaR | All days | Calm (4,170) | Stress (892) | Quantile loss, all days (x 0.0001) |
|---|---|---|---|---|
| A. Historical | 1.28% | 0.74% | **3.81%** | 3.09 |
| B. GARCH | 1.34% | 1.20% | **2.02%** | 2.30 |
| C. HMM + GARCH | 1.34% | 1.22% | **1.91%** | 2.30 |

- All three models are exceeded too often in stressed markets (Kupiec p-value below 0.05).
- GARCH does much better than the baseline under stress and on quantile loss.
- Adding the HMM changes very little. C has one exceedance fewer than B under stress.
- A has the total count closest to 1% of the three, but its exceedances come in clusters and are concentrated in stressed markets.

Full tables, including 95% VaR, crisis windows and VIX thresholds of 20 and 30, are in [`results/`](results). One model specification was tried; no parameter was changed after seeing results.

## Run it

Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/download_data.py   # Yahoo Finance, cached in data/
.venv/bin/python scripts/run_all.py         # rewrites results/
```

Yahoo recalculates adjusted prices after each dividend, so a new download can change the last decimals.

## Data

Portfolio: SPY 40%, TLT 30%, EFA 10%, IWM 10%, GLD 10%, rebalanced daily. Adjusted prices from Yahoo Finance, November 2004 to December 2026, keeping only dates with all five prices. The VIX is used for evaluation only.

No Yahoo prices are stored in this repository. `results/var_daily.csv` holds the daily portfolio returns derived from them. `sample_data/` holds synthetic prices, not market data.

## Limits

- VaR says how often losses exceed a level, not how large they are.
- Two regimes are a simplification, and the HMM reacts after a shock, not before.
- Model C needs 250 past residuals in a regime. Otherwise it equals B, which happens on 316 stress days, all between 2007 and 2011.
- One portfolio, chosen by the author, made of ETFs that still exist.
- Few exceedances are expected at 99% under stress, so the tests have little power. At a VIX threshold of 30, C is no longer rejected (9 exceedances in 450 days).
- GARCH treats a large gain like a large loss.

## Attribution

- Data: Yahoo Finance through `yfinance`.
- Libraries: NumPy, pandas, SciPy, arch, hmmlearn, Streamlit, Plotly, pytest.
- The GARCH and HMM fitting steps are adapted from an earlier project by the author.
- Built with the help of Claude Code.

Educational tool. Not investment advice, and no promise of returns.
