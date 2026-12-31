import numpy as np
import pandas as pd
import pytest

from src import evaluate


@pytest.mark.parametrize(
    "days, hits, level, lr, p_value",
    [(250, 4, 0.99, 0.769, 0.381), (250, 7, 0.99, 5.497, 0.019), (250, 12, 0.95, 0.021, 0.884), (1000, 20, 0.99, 7.827, 0.005)],
)
def test_kupiec_control_values(days, hits, level, lr, p_value):
    result = evaluate.kupiec(days, hits, level)

    assert result.lr == pytest.approx(lr, abs=0.0005)
    # 0.381 is the p-value of the LR rounded to 0.769; the unrounded one is 0.3805
    assert result.p_value == pytest.approx(p_value, abs=0.001)


def test_kupiec_with_no_exceedance_is_finite():
    assert evaluate.kupiec(100, 0, 0.99).lr == pytest.approx(-200 * np.log(0.99))


def test_christoffersen_flags_clusters_and_not_spread_out_hits():
    clustered = np.array([0] * 100 + [1] * 10 + [0] * 100, dtype=bool)
    spread = np.tile(np.array([0] * 20 + [1], dtype=bool), 10)

    assert evaluate.christoffersen(clustered).p_value < 0.001
    assert evaluate.christoffersen(spread).p_value > 0.05


def test_christoffersen_by_hand():
    hits = np.array([0, 0, 1, 1, 0], dtype=bool)  # transitions: 00, 01, 11, 10 once each

    # both conditional rates equal the overall rate of 1/2
    assert evaluate.christoffersen(hits).lr == pytest.approx(0.0)


def test_quantile_loss_by_hand():
    returns = np.array([0.01, -0.03])
    var = np.array([0.02, 0.02])

    # day 1: 0.01 * (0.01 + 0.02) = 0.0003; day 2: (0.01 - 1) * (-0.01) = 0.0099
    assert evaluate.quantile_loss(returns, var, 0.99) == pytest.approx((0.0003 + 0.0099) / 2)


def dated(values, start="2020-02-19"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_vix_stress_uses_the_previous_session():
    vix = dated([30.0, 10.0, 25.0, 10.0])

    stress = evaluate.vix_stress(vix, vix.index, threshold=25)

    assert stress.iloc[1:].tolist() == [True, False, True]
    assert pd.isna(stress.iloc[0])


def test_vix_stress_ignores_non_trading_days_and_refuses_gaps():
    vix = dated([30.0, 10.0, 26.0, 10.0])
    sessions = vix.index.delete(2)

    assert evaluate.vix_stress(vix, sessions, threshold=25).iloc[1:].tolist() == [True, False]
    with pytest.raises(ValueError):
        evaluate.vix_stress(vix.iloc[:2], vix.index, threshold=25)


@pytest.mark.parametrize(
    "rate, p_value, expected",
    [(0.038, 0.001, "Underestimates risk"), (0.007, 0.02, "Too cautious"), (0.013, 0.2, "No clear failure"), (0.1, np.nan, "Count only")],
)
def test_verdict_in_plain_words(rate, p_value, expected):
    assert evaluate.verdict(rate, 0.99, p_value) == expected


def test_evaluation_table():
    index = pd.bdate_range("2020-02-19", periods=6)
    returns = pd.Series([-0.03, 0.0, -0.03, 0.0, 0.0, 0.0], index=index)
    forecasts = {("A", 0.99): pd.Series(0.02, index=index)}
    stress = pd.Series([True, True, False, False, False, False], index=index)

    table = evaluate.evaluate(returns, forecasts, stress).set_index("period")

    assert table.loc["total", ["days", "exceedances"]].tolist() == [6, 2]
    assert table.loc["stress", ["days", "exceedances"]].tolist() == [2, 1]
    assert table.loc["calm", ["days", "exceedances"]].tolist() == [4, 1]
    assert table.loc["covid", "exceedances"] == 2
    assert pd.isna(table.loc["covid", "kupiec_p"])
    assert pd.notna(table.loc["total", "christoffersen_p"])
    assert pd.isna(table.loc["stress", "christoffersen_p"])
    assert "2008" not in table.index
