import numpy as np
import pandas as pd
import pytest

from src import data

DATES = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])


def prices_with_a_hole():
    frame = pd.DataFrame({t: [100.0, 101.0, 102.0, 103.0] for t in data.TICKERS}, index=DATES)
    frame.loc[DATES[1], "GLD"] = np.nan
    return frame


def test_clean_keeps_only_common_dates_and_fills_nothing():
    clean = data.clean_prices(prices_with_a_hole())

    assert list(clean.index) == [DATES[0], DATES[2], DATES[3]]
    assert not clean.isna().any().any()


def test_portfolio_return_is_weighted_sum_of_simple_returns():
    prices = pd.DataFrame(
        {"SPY": [100, 110], "EFA": [100, 100], "IWM": [100, 100], "TLT": [100, 90], "GLD": [100, 120]},
        index=DATES[:2],
    )

    returns = data.portfolio_returns(prices)

    # 0.4*10% + 0.3*(-10%) + 0.1*20% = 3%
    assert list(returns.index) == [DATES[1]]
    assert returns.iloc[0] == pytest.approx(0.03)


def test_return_after_a_hole_spans_the_hole():
    returns = data.portfolio_returns(data.clean_prices(prices_with_a_hole()))

    assert returns.loc[DATES[2]] == pytest.approx(0.02)


@pytest.mark.parametrize("weights", [{"SPY": 0.5}, {"SPY": 1.5, "TLT": -0.5}, {"ABC": 1.0}])
def test_bad_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        data.portfolio_returns(prices_with_a_hole().dropna(), weights)


def test_todays_unfinished_session_is_dropped():
    prices = prices_with_a_hole()

    during = data.drop_unfinished_session(prices, pd.Timestamp("2020-01-07 11:00", tz="America/New_York"))
    after = data.drop_unfinished_session(prices, pd.Timestamp("2020-01-07 17:00", tz="America/New_York"))

    assert during.index[-1] == DATES[2]
    assert after.index[-1] == DATES[3]


def test_synthetic_sample_loads_offline():
    sample = data.load_sample()

    assert list(sample.columns) == list(data.TICKERS)
    assert len(sample) > 1000
    assert (sample > 0).all().all()
