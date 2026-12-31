import numpy as np
import pandas as pd

from src import simulate


def test_market_is_reproducible_and_has_two_regimes():
    market = simulate.simulate_market(seed=0)

    pd.testing.assert_frame_equal(market, simulate.simulate_market(seed=0))
    assert len(market) == 2500
    assert set(market["stress"].unique()) == {False, True}
    assert not market["portfolio"].equals(simulate.simulate_market(seed=1)["portfolio"])


def test_true_var_is_exceeded_at_the_promised_rate():
    markets = pd.concat([simulate.simulate_market(seed) for seed in range(60)])

    for level, promised, tolerance in [(0.99, 0.01, 0.0012), (0.95, 0.05, 0.0025)]:
        rate = (markets["portfolio"] < -markets[f"var_true_{level * 100:.0f}"]).mean()
        assert abs(rate - promised) < tolerance


def test_volatility_clusters_and_tails_are_fat():
    returns = simulate.simulate_market(seed=3)["portfolio"]

    assert returns.abs().autocorr() > 0.1
    assert returns.kurt() > 3


def test_score_market_rows():
    rows = simulate.score_market(seed=0, days=800)

    assert set(rows["model"]) == {"A", "B", "C", "true"}
    assert set(rows["regime"]) == {"total", "calm", "stress"}
    total = rows[(rows.regime == "total") & (rows.level == 0.99)].set_index("model")
    assert (total["days"] == 300).all()
    assert total.loc["true", "var_error"] == 0
    assert (total.loc[["A", "B", "C"], "var_error"] > 0).all()
    for column in ("hmm_accuracy", "hmm_recall", "hmm_precision"):
        assert rows[column].between(0, 1).all()


def test_summary_pools_the_markets():
    rows = pd.concat([simulate.score_market(seed, days=600) for seed in (0, 1)])

    summary = simulate.summarise(rows).set_index(["model", "level", "regime"])

    assert summary.loc[("A", 0.99, "total"), "days"] == 200
    assert summary.loc[("A", 0.99, "total"), "markets"] == 2
