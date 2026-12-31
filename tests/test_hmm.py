import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src import models, var

PARAMS = models.HmmParams(
    start=np.array([0.7, 0.3]),
    transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
    means=np.array([0.05, -0.1]),
    variances=np.array([0.5, 4.0]),
)
VALUES = np.array([0.2, -0.4, -3.0, 2.5, 0.1, -0.2])


def brute_force_filtered(values, params):
    """P(state of the last day | values), by summing over every possible path."""
    weights = np.zeros(2)
    for path in itertools.product((0, 1), repeat=len(values)):
        p = params.start[path[0]]
        for i, state in enumerate(path):
            if i:
                p *= params.transition[path[i - 1], state]
            p *= norm.pdf(values[i], params.means[state], np.sqrt(params.variances[state]))
        weights[path[-1]] += p
    return weights / weights.sum()


def test_forward_filter_matches_brute_force():
    filtered, predicted = models.forward_filter(VALUES, PARAMS)

    for t in range(len(VALUES)):
        assert filtered[t] == pytest.approx(brute_force_filtered(VALUES[: t + 1], PARAMS))
    assert predicted[0] == pytest.approx(PARAMS.start)
    assert predicted[1:] == pytest.approx(filtered @ PARAMS.transition)


def test_forward_filter_is_unchanged_on_truncated_history():
    full, _ = models.forward_filter(VALUES, PARAMS)
    short, _ = models.forward_filter(VALUES[:4], PARAMS)

    assert full[:4] == pytest.approx(short)


def test_forward_filter_survives_an_extreme_return():
    filtered, _ = models.forward_filter(np.array([0.0, -200.0]), PARAMS)

    assert filtered[1] == pytest.approx([0.0, 1.0])


def alternating_returns(n=800, block=50, seed=3):
    rng = np.random.default_rng(seed)
    stressed = (np.arange(n) // block) % 2 == 1
    index = pd.bdate_range("2015-01-01", periods=n)
    values = rng.standard_normal(n) * np.where(stressed, 0.025, 0.005)
    return pd.Series(values, index=index, name="portfolio")


def test_stress_state_has_the_larger_variance():
    params, stress, converged = models.fit_hmm(alternating_returns().to_numpy() * 100)

    assert converged
    assert params.variances[stress] == params.variances.max()


def test_model_c_uses_regime_residuals_when_there_are_enough():
    returns = alternating_returns()

    result = var.hmm_garch_var(returns)

    forecast_days = len(returns) - var.WARMUP
    assert result.fallback.sum() < forecast_days
    assert not np.allclose(result.var.iloc[500:], var.garch_var(returns).var.iloc[500:])


def test_model_c_falls_back_to_model_b_for_a_small_regime(monkeypatch):
    monkeypatch.setattr(var, "MIN_REGIME_RESIDUALS", 10_000)
    returns = alternating_returns()

    result = var.hmm_garch_var(returns)

    assert result.fallback.sum() == len(returns) - var.WARMUP
    assert not result.fallback.iloc[: var.WARMUP].any()
    pd.testing.assert_frame_equal(result.var, var.garch_var(returns).var)


@pytest.mark.parametrize("cut", [521, 600, 700])
def test_model_c_ignores_day_t_and_after(cut):
    returns = alternating_returns()
    changed = returns.copy()
    changed.iloc[cut:] = -0.5

    before = var.hmm_garch_var(returns)
    after = var.hmm_garch_var(changed)

    pd.testing.assert_frame_equal(before.var.iloc[: cut + 1], after.var.iloc[: cut + 1])
    pd.testing.assert_series_equal(before.stress_probability.iloc[: cut + 1], after.stress_probability.iloc[: cut + 1])
