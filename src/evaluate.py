"""Backtests of a VaR series: Kupiec, Christoffersen, quantile loss."""
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

VIX_THRESHOLD = 25
CRISES = {
    "2008": ("2008-09-01", "2009-03-31"),
    "covid": ("2020-02-19", "2020-04-30"),
    "2022": ("2022-01-03", "2022-10-31"),
}


class TestResult(NamedTuple):
    lr: float
    p_value: float


def _likelihood_ratio(log_restricted, log_free):
    lr = max(-2 * (log_restricted - log_free), 0.0)
    return TestResult(float(lr), float(chi2.sf(lr, df=1)))


def _log_likelihood(misses, hits, probability):
    return xlogy(misses, 1 - probability) + xlogy(hits, probability)


def kupiec(days, exceedances, level):
    """Is the number of exceedances compatible with 1 - level?"""
    quiet = days - exceedances
    return _likelihood_ratio(
        _log_likelihood(quiet, exceedances, 1 - level),
        _log_likelihood(quiet, exceedances, exceedances / days),
    )


def christoffersen(hits):
    """Independence test: is an exceedance more likely the day after an exceedance?"""
    previous, current = np.asarray(hits[:-1], bool), np.asarray(hits[1:], bool)
    n00, n01 = np.sum(~previous & ~current), np.sum(~previous & current)
    n10, n11 = np.sum(previous & ~current), np.sum(previous & current)
    after_quiet = n01 / max(n00 + n01, 1)
    after_hit = n11 / max(n10 + n11, 1)
    overall = (n01 + n11) / len(current)
    return _likelihood_ratio(
        _log_likelihood(n00 + n10, n01 + n11, overall),
        _log_likelihood(n00, n01, after_quiet) + _log_likelihood(n10, n11, after_hit),
    )


def quantile_loss(returns, var, level):
    """Mean pinball loss of the quantile forecast -VaR. Lower is better."""
    error = np.asarray(returns) + np.asarray(var)  # return minus quantile
    return float(np.mean((1 - level - (error < 0)) * error))


def vix_stress(vix, sessions, threshold=VIX_THRESHOLD):
    """True when the VIX of the previous trading session is at or above the threshold."""
    aligned = vix.reindex(sessions)
    if aligned.isna().any():
        raise ValueError(f"No VIX for {int(aligned.isna().sum())} trading sessions")
    previous = aligned.shift(1)
    return (previous >= threshold).astype("boolean").mask(previous.isna())


def evaluate(returns, forecasts, stress):
    """One row per model, level and period.

    forecasts maps (model, level) to a VaR series on the same dates as returns.
    Crisis windows are counts only; Christoffersen is for the whole sample only.
    """
    if stress.isna().any():
        raise ValueError("The stress regime is unknown for some forecast days")
    stress = stress.astype(bool)
    rows = []
    for (model, level), var in forecasts.items():
        periods = {"total": pd.Series(True, index=returns.index), "calm": ~stress, "stress": stress}
        for name, (first, last) in CRISES.items():
            periods[name] = pd.Series((returns.index >= first) & (returns.index <= last), index=returns.index)
        for period, mask in periods.items():
            if mask.any():
                rows.append(_row(model, level, period, returns[mask], var[mask]))
    return pd.DataFrame(rows)


def _row(model, level, period, returns, var):
    hits = (returns < -var).to_numpy()
    days, exceedances = len(hits), int(hits.sum())
    row = {
        "model": model,
        "level": level,
        "period": period,
        "days": days,
        "exceedances": exceedances,
        "expected": days * (1 - level),
        "rate": exceedances / days,
    }
    blank = TestResult(np.nan, np.nan)
    tested = period not in CRISES
    count_test = kupiec(days, exceedances, level) if tested else blank
    cluster_test = christoffersen(hits) if period == "total" else blank
    return {
        **row,
        "kupiec_lr": count_test.lr,
        "kupiec_p": count_test.p_value,
        "christoffersen_lr": cluster_test.lr,
        "christoffersen_p": cluster_test.p_value,
        "quantile_loss": quantile_loss(returns, var, level) if tested else np.nan,
    }


def verdict(rate, level, p_value):
    """One exceedance count in plain words (Kupiec at 5%)."""
    if pd.isna(p_value):
        return "Count only"
    if p_value >= 0.05:
        return "No clear failure"
    return "Underestimates risk" if rate > 1 - level else "Too cautious"
