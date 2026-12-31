# When Does Your Risk Model Lie?

*Tagline: Your VaR promises 1% bad days. We check what it delivers when markets are stressed.*

## The problem

Value-at-Risk is one of the most quoted risk numbers in finance. "99% VaR of 2%" sounds like a guarantee: only 1 day in 100 should be worse. The average over many years can look fine while the model fails exactly when it matters.

## Who it is for

Students and new investors who see a VaR number and trust it.

## What it does

One page compares three VaR models on a portfolio of five ETFs:

- the share of days worse than the VaR, in calm and stressed markets
- a chart of returns against the three VaR, with zooms on 2008, Covid and 2022
- a verdict in plain words for each model and period
- a test on 100 simulated markets where the true risk is known
- a visible list of what the tool cannot tell you

You can change the portfolio weights and the models are re-estimated.

## Data

Adjusted daily prices of SPY, EFA, IWM, TLT and GLD from Yahoo Finance, November 2004 to December 2026. The VIX is used only to label calm and stress days. A synthetic sample ships with the repository.

## AI methods

A 2-state Gaussian hidden Markov model learns calm and stress regimes from returns, without labels. It is combined with a GARCH(1,1) volatility model and compared with GARCH alone and with the historical baseline. The regime forecast uses a hand-written forward filter, because the library's `predict_proba` also reads the future.

## Key design choices

- No forecast uses data from its own day or later, and tests enforce it.
- Stress is defined by the previous day's VIX, not by our own HMM, so model C gets no advantage.
- Parameters were set before any result and not changed afterwards.
- A simulation with a known true VaR checks what market data alone cannot.

## Results

From 14 November 2006 to 30 December 2026 (5,062 days), the historical 99% VaR was exceeded on 3.81% of stressed days, GARCH on 2.02% and HMM + GARCH on 1.91%, against 1% promised. All three fail the Kupiec test under stress.

## What we learned

The HMM added almost nothing to GARCH. In the simulation it identified the regime on 82% of days, less than always answering "calm" (83%). GARCH volatility already captures most of what the regime was meant to add. We report this instead of tuning the model until it wins.

## Limits and risks

VaR says nothing about the size of losses. The HMM reacts after shocks. One default portfolio, two regimes, and few observations at 99% under stress. Check calm and stress separately before trusting any VaR.

This is an educational tool, not investment advice.

## Built with

Python, NumPy, pandas, SciPy, arch, hmmlearn, Streamlit, Plotly, pytest. Developed with Claude Code. The GARCH and HMM fitting steps are adapted from an earlier project by the author.

Repository: https://github.com/palucas2/risk-model-lies
