# When Does Your Risk Model Lie?

A 99% Value-at-Risk (VaR) promises that only 1 day in 100 will be worse. This app checks how often that really happens, in calm and in stressed markets, for three models.

**Who it is for:** students and new investors who see a VaR number and trust it.

On the default portfolio, the usual historical VaR promised 1% bad days and got **3.8%** when markets were stressed.

## Run the app

Python 3.12.

```bash
git clone https://github.com/palucas2/risk-model-lies.git
cd risk-model-lies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

The app opens on results already saved in `results/`, so it needs no download. If you change the portfolio weights, it downloads prices and re-estimates the models, which takes about a minute. If Yahoo Finance does not answer, it switches to the synthetic sample and says so.

## Models and AI method

| Model | VaR for day t |
|---|---|
| A. Historical (baseline) | Quantile of the previous 500 returns |
| B. GARCH(1,1) | Mean plus forecast volatility times a quantile of past standardised residuals |
| C. HMM + GARCH | As B, using past residuals from the regime predicted for day t |

The machine learning part is a 2-state Gaussian hidden Markov model. It learns a calm and a stress regime from returns alone, without labels. Its parameters are fitted by expectation-maximisation, and the regime for day t comes from a hand-written forward filter. The `predict_proba` function in hmmlearn is not used, because it also reads future observations. No language model or deep learning is used.

## Design choices

- One-day VaR at 95% and 99%. First forecast after 500 days, parameters re-estimated every 21 days on all past returns.
- No forecast uses data from day t or later. Tests change the future and check that past VaR values stay the same.
- Calm and stress are defined by the previous day's VIX (25 or more is stress), not by the HMM, which would favour model C.
- Exceedances are tested with Kupiec (count) and Christoffersen (clustering). Quantile loss compares overall quality.
- A regime with fewer than 250 past residuals falls back to model B.

## Results against the baseline

Period: 5,062 forecast days, 14 November 2006 to 30 December 2026. One model specification was tried, and no parameter was changed after seeing results. No trading is simulated, so there are no costs.

| 99% VaR (1% promised) | All days | Calm (4,170) | Stress (892) | Quantile loss x 0.0001 |
|---|---|---|---|---|
| A. Historical (baseline) | 1.28% | 0.74% | **3.81%** | 3.09 |
| B. GARCH | 1.34% | 1.20% | **2.02%** | 2.30 |
| C. HMM + GARCH | 1.34% | 1.22% | **1.91%** | 2.30 |

- All three models are exceeded too often in stressed markets (Kupiec p-value below 0.05).
- GARCH is much better than the baseline under stress and on quantile loss.
- Adding the HMM changes very little: one exceedance fewer than GARCH under stress.
- Over all days, GARCH and HMM + GARCH are also exceeded too often (1.34%, Kupiec p = 0.02). The baseline is not rejected on the total (p = 0.052), but only because being too cautious when calm offsets its failures under stress.
- Exceedances cluster for all three models (Christoffersen p-value below 0.05).

### Reference test: 100 simulated markets

Each market has 2,500 days with a known calm or stress regime, clustered volatility and Student-t tails, so the true VaR is known.

| 99% VaR | All days | Stress days | Average gap to true VaR |
|---|---|---|---|
| A. Historical | 1.35% | 5.35% | 66% |
| B. GARCH | 1.09% | 2.98% | 17% |
| C. HMM + GARCH | 1.15% | 3.15% | 18% |
| True VaR | 0.95% | 1.40% | 0% |

Here the HMM does not help. It names the right regime on 82% of days, while always answering "calm" would score 83%. On average across markets, it finds 60% of stress days and 49% of its stress alarms are right. The true VaR is exceeded on 1.40% of stress days because it knows yesterday's regime but not today's, and those rows are picked by today's.

Full tables, including 95% VaR, crisis windows and VIX thresholds of 20 and 30, are in [`results/`](results).

## Limits and risks

- VaR says how often losses pass a level, not how large they are.
- The HMM reacts after a shock, not before. Two regimes are a simplification.
- Model C equals model B on 316 days that the HMM called stress (2007 to 2011), where the regime had too little history. That includes 253 of the 892 VIX stress days, which dilutes the comparison between B and C.
- One default portfolio, chosen by the author, made of ETFs that still exist.
- Few exceedances are expected at 99% under stress, so the tests have little power. With a VIX threshold of 30, model C is no longer rejected (9 exceedances in 450 days).
- GARCH treats a large gain like a large loss.
- The simulated markets were designed by the author. Other designs could rank the models differently.

## What to verify before relying on it

- Check the calm and stress rows, not only the total. A good total can hide failures that cancel out.
- Check the period. A model that passed over 20 years can fail for months.
- Ask how large the losses were on exceedance days. This tool does not answer that.
- With your own weights, check the dates and whether the app fell back to synthetic data.

## Data

Portfolio: SPY 40%, TLT 30%, EFA 10%, IWM 10%, GLD 10%, rebalanced daily. Adjusted daily prices from Yahoo Finance, November 2004 to December 2026, keeping only dates with all five prices. The VIX is used for evaluation only.

No Yahoo price tables are stored here. `results/var_daily.csv` holds daily portfolio returns derived from them. `sample_data/` holds synthetic prices, not market data.

## Reproduce the results

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/download_data.py    # Yahoo Finance, cached in data/
.venv/bin/python scripts/run_all.py          # results on market data
.venv/bin/python scripts/run_simulation.py   # 100 simulated markets, a few minutes
```

Yahoo recalculates adjusted prices after each dividend, so a new download can change the last decimals.

## Attribution

- Author: Pierre-Antoine Lucas.
- Data: Yahoo Finance (ETF prices and VIX) through `yfinance`.
- Libraries: NumPy, pandas, SciPy, arch, hmmlearn, Streamlit, Plotly, pytest.
- Pre-existing code: the GARCH and HMM fitting steps are adapted from an earlier project by the author.
- AI assistance: code and text were written with Claude Code.

Educational tool. Not investment advice, and no promise of returns.
