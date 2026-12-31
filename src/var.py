"""One-day VaR, written as a positive loss. The forecast for day t uses days before t only."""
from typing import NamedTuple

import numpy as np
import pandas as pd

from src import models

LEVELS = (0.95, 0.99)
WARMUP = 500  # first forecast after this many days
HIST_WINDOW = 500
REFIT_EVERY = 21
PERCENT = 100.0  # models are fitted on returns in percent for numerical stability
STRESS_THRESHOLD = 0.5
MIN_REGIME_RESIDUALS = 250


class GarchVaR(NamedTuple):
    var: pd.DataFrame
    refits: int
    failed_refits: int


class HmmGarchVaR(NamedTuple):
    var: pd.DataFrame
    stress_probability: pd.Series  # predicted for day t from days before t
    fallback: pd.Series  # True when the regime was too small and all residuals were used
    hmm_refits: int
    hmm_failed_refits: int


class GarchBlock(NamedTuple):
    """Days [start, end) share the parameters estimated on the days before start."""

    start: int
    end: int
    params: models.GarchParams
    variances: np.ndarray  # element t depends on days before t


def historical_var(returns, levels=LEVELS):
    """Model A: quantile of the previous 500 returns."""
    window = returns.rolling(HIST_WINDOW, min_periods=HIST_WINDOW)
    return pd.DataFrame({level: -window.quantile(1 - level).shift(1) for level in levels})


def garch_var(returns, levels=LEVELS):
    """Model B: mean + forecast volatility x quantile of past standardised residuals."""
    values = returns.to_numpy(dtype=float) * PERCENT
    forecasts = np.full((len(values), len(levels)), np.nan)
    blocks, failed = _garch_blocks(values)

    for block in blocks:
        for t in range(block.start, block.end):
            residuals = _residuals(values, block, t)
            forecasts[t] = _var_forecast(block, t, residuals, levels)

    return GarchVaR(_frame(forecasts, returns, levels), len(blocks), failed)


def hmm_garch_var(returns, levels=LEVELS):
    """Model C: like B, using past residuals from the regime predicted for day t."""
    values = returns.to_numpy(dtype=float) * PERCENT
    forecasts = np.full((len(values), len(levels)), np.nan)
    stress_probability = np.full(len(values), np.nan)
    blocks, _ = _garch_blocks(values)
    fallback = np.zeros(len(values), dtype=bool)
    fitted, refits, failed = None, 0, 0

    for block in blocks:
        params, stress_state, converged = models.fit_hmm(values[: block.start])
        refits += 1
        if converged:
            fitted = (params, stress_state)
        else:
            failed += 1
            if fitted is None:
                raise RuntimeError("The first HMM fit did not converge")

        _, predicted = models.forward_filter(values[: block.end - 1], fitted[0])
        probability = predicted[:, fitted[1]]
        # Past days are labelled like day t: from what was known before each of them.
        stressed = probability > STRESS_THRESHOLD
        for t in range(block.start, block.end):
            residuals = _residuals(values, block, t)
            same_regime = residuals[stressed[:t] == stressed[t]]
            if len(same_regime) < MIN_REGIME_RESIDUALS:
                same_regime = residuals
                fallback[t] = True
            forecasts[t] = _var_forecast(block, t, same_regime, levels)
            stress_probability[t] = probability[t]

    return HmmGarchVaR(
        _frame(forecasts, returns, levels),
        pd.Series(stress_probability, index=returns.index, name="stress_probability"),
        pd.Series(fallback, index=returns.index, name="hmm_fallback"),
        refits,
        failed,
    )


def _garch_blocks(values):
    """Re-estimate GARCH every 21 days on all past returns. Returns (blocks, failed fits)."""
    blocks, params, failed = [], None, 0
    for start in range(WARMUP, len(values), REFIT_EVERY):
        history = values[:start]
        candidate, converged = models.fit_garch(history)
        if converged:
            params = candidate
        else:
            failed += 1
            if params is None:
                raise RuntimeError("The first GARCH fit did not converge")
        end = min(start + REFIT_EVERY, len(values))
        variances = models.garch_variances(values[: end - 1], params, initial=history.var())
        blocks.append(GarchBlock(start, end, params, variances))
    return blocks, failed


def _residuals(values, block, t):
    """Standardised residuals of all days before t, under the block's parameters."""
    return (values[:t] - block.params.mu) / np.sqrt(block.variances[:t])


def _var_forecast(block, t, residuals, levels):
    quantiles = np.quantile(residuals, [1 - level for level in levels])
    return -(block.params.mu + np.sqrt(block.variances[t]) * quantiles) / PERCENT


def _frame(forecasts, returns, levels):
    return pd.DataFrame(forecasts, index=returns.index, columns=list(levels))
