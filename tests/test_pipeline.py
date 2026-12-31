import json

import pandas as pd

from src import data, pipeline

RESULTS = data.ROOT / "results"


def test_daily_table_and_scoring_on_the_synthetic_sample():
    returns = data.portfolio_returns(data.load_sample())

    daily, info = pipeline.build_daily(returns)

    assert info["forecast_days"] == len(returns) - 500
    assert {"portfolio", "var_a_99", "var_b_95", "var_c_99", "hmm_stress_probability"} <= set(daily.columns)
    table = pipeline.score(daily)  # no VIX for synthetic data: all days only
    assert set(table["period"]) == {"total"}
    assert set(table["model"]) == {"A", "B", "C"}


def test_committed_results_match_each_other():
    daily = pd.read_csv(RESULTS / "var_daily.csv", index_col="date", parse_dates=True)
    table = pd.read_csv(RESULTS / "evaluation.csv")
    info = json.loads((RESULTS / "run_info.json").read_text())

    scored = daily.dropna(subset=["var_c_99"])
    row = table[(table.model == "A") & (table.level == 0.99) & (table.period == "total")].iloc[0]

    assert info["forecast_days"] == len(scored) == row["days"]
    assert int((scored.portfolio < -scored.var_a_99).sum()) == row["exceedances"]
