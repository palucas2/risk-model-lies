"""Regression tests for problems found in the final code review."""
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import data, pipeline, simulate

APP = str(data.ROOT / "app.py")
CUSTOM = {"SPY": 60, "EFA": 0, "IWM": 0, "TLT": 40, "GLD": 0}


@pytest.fixture(autouse=True)
def empty_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def market(days):
    prices = data.load_sample().iloc[:days]
    vix = pd.Series(np.random.default_rng(0).uniform(10, 45, days), index=prices.index, name=data.VIX_TICKER)
    return prices, vix


def test_new_prices_are_not_answered_from_the_cache():
    import app

    weights = tuple(data.DEFAULT_WEIGHTS.items())
    old, _ = app.compute(weights, *market(600), "yahoo")
    new, _ = app.compute(weights, *market(700), "yahoo")

    assert new.index[-1] > old.index[-1]


@pytest.mark.parametrize("problem", ["vix gap", "short history"])
def test_unusable_yahoo_data_falls_back_instead_of_crashing(monkeypatch, problem):
    prices, vix = market(400 if problem == "short history" else 700)
    if problem == "vix gap":
        vix = vix.drop(vix.index[300])
    monkeypatch.setattr(
        data, "download_close", lambda tickers: vix.to_frame() if list(tickers) == [data.VIX_TICKER] else prices
    )
    app = AppTest.from_file(APP, default_timeout=180).run()

    for ticker, weight in CUSTOM.items():
        app.number_input(key=f"weight_{ticker}").set_value(weight)
    app.button[0].click().run()

    assert not app.exception
    assert "synthetic" in app.title[0].value.lower()
    shown = " ".join(str(element.value) for element in app.caption)
    assert "Adjusted prices from Yahoo" not in shown
    assert "Shaded days" not in shown


def test_sensitivity_threshold_is_really_used():
    prices, vix = market(700)
    daily, _ = pipeline.build_daily(data.portfolio_returns(prices))

    stress_days = {
        threshold: pipeline.score(daily, vix, threshold).query("period == 'stress'")["days"].iloc[0]
        for threshold in (20, 30)
    }

    assert stress_days[20] > stress_days[30]


@pytest.mark.parametrize("day", [1, 700, 1500])
def test_true_var_ignores_the_regime_and_shock_of_its_own_day(day):
    shocks, draws = simulate.random_inputs(seed=0, days=2000)
    changed_shocks, changed_draws = shocks.copy(), draws.copy()
    changed_shocks[day : day + 50] = 8.0
    changed_draws[day:] = 0.999999  # forces a regime switch

    before = simulate.build_market(shocks, draws)
    after = simulate.build_market(changed_shocks, changed_draws)

    assert not before["stress"].equals(after["stress"])
    columns = ["var_true_95", "var_true_99"]
    pd.testing.assert_frame_equal(before[columns].iloc[: day + 1], after[columns].iloc[: day + 1])
