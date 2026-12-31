import numpy as np
import pandas as pd
import pytest

from src import models, var

N = 800


def synthetic_returns(seed=1):
    rng = np.random.default_rng(seed)
    vol = np.where(np.arange(N) < 650, 0.006, 0.025)
    index = pd.bdate_range("2015-01-01", periods=N)
    return pd.Series(rng.standard_t(5, N) * vol * np.sqrt(3 / 5), index=index, name="portfolio")


MODELS = {
    "historical": var.historical_var,
    "garch": lambda r: var.garch_var(r).var,
    "hmm_garch": lambda r: var.hmm_garch_var(r).var,
}


@pytest.mark.parametrize("name", MODELS)
def test_first_forecast_comes_after_500_days(name):
    result = MODELS[name](synthetic_returns())

    assert result.iloc[:500].isna().all().all()
    assert result.iloc[500:].notna().all().all()
    assert list(result.columns) == [0.95, 0.99]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("cut", [500, 521, 600])
def test_changing_day_t_and_after_changes_nothing_up_to_t(name, cut):
    returns = synthetic_returns()
    changed = returns.copy()
    changed.iloc[cut:] = -0.5

    before = MODELS[name](returns)
    after = MODELS[name](changed)

    pd.testing.assert_frame_equal(before.iloc[: cut + 1], after.iloc[: cut + 1])


@pytest.mark.parametrize("name", MODELS)
def test_truncated_history_gives_the_same_forecasts(name):
    returns = synthetic_returns()

    full = MODELS[name](returns)
    short = MODELS[name](returns.iloc[:590])

    pd.testing.assert_frame_equal(full.iloc[:590], short)


def test_historical_var_is_the_quantile_of_the_previous_500_days():
    returns = synthetic_returns()

    result = var.historical_var(returns)

    assert result[0.99].iloc[600] == pytest.approx(-np.quantile(returns.iloc[100:600], 0.01))
    assert result[0.95].iloc[600] == pytest.approx(-np.quantile(returns.iloc[100:600], 0.05))


def test_garch_variance_recursion_by_hand():
    params = models.GarchParams(mu=0.0, omega=0.1, alpha=0.2, beta=0.7)

    variances = models.garch_variances(np.array([1.0, -2.0]), params, initial=1.0)

    # 1.0, then 0.1 + 0.2*1 + 0.7*1.0 = 1.0, then 0.1 + 0.2*4 + 0.7*1.0 = 1.6
    assert variances == pytest.approx([1.0, 1.0, 1.6])


def test_garch_reacts_faster_than_historical_to_a_volatility_jump():
    returns = synthetic_returns()

    historical = var.historical_var(returns)[0.99]
    garch = var.garch_var(returns).var[0.99]

    assert garch.iloc[670] / garch.iloc[649] > historical.iloc[670] / historical.iloc[649]


def test_garch_reports_its_refits():
    result = var.garch_var(synthetic_returns())

    assert result.refits == 15  # days 500, 521, ... 794
    assert result.failed_refits == 0
