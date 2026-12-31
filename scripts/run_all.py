"""Regenerate results/ from the cached prices in data/."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data, evaluate, var  # noqa: E402

RESULTS_DIR = data.ROOT / "results"
SENSITIVITY_THRESHOLDS = (20, 30)


def load_cache(name):
    path = data.CACHE_DIR / name
    if not path.exists():
        raise SystemExit(f"No cached {name}. Run scripts/download_data.py first.")
    return pd.read_csv(path, index_col="date", parse_dates=True)


def run_evaluation(returns, forecasts, vix):
    """Score every model from the first forecast on, for each VIX threshold."""
    scored = returns.index[var.WARMUP:]
    series = {key: values.loc[scored] for key, values in forecasts.items()}
    tables = {}
    for threshold in (evaluate.VIX_THRESHOLD, *SENSITIVITY_THRESHOLDS):
        stress = evaluate.vix_stress(vix, returns.index, threshold)
        tables[threshold] = evaluate.evaluate(returns.loc[scored], series, stress.loc[scored])
    return tables


def main():
    returns = data.portfolio_returns(load_cache("prices.csv"))
    historical = var.historical_var(returns)
    garch = var.garch_var(returns)

    hmm = var.hmm_garch_var(returns)

    daily = pd.concat(
        [
            returns,
            historical.rename(columns=lambda level: f"var_a_{level * 100:.0f}"),
            garch.var.rename(columns=lambda level: f"var_b_{level * 100:.0f}"),
            hmm.var.rename(columns=lambda level: f"var_c_{level * 100:.0f}"),
            hmm.stress_probability.rename("hmm_stress_probability"),
            hmm.fallback.astype(int),
        ],
        axis=1,
    )
    vix = load_cache("vix.csv")[data.VIX_TICKER]
    models = {"A": historical, "B": garch.var, "C": hmm.var}
    forecasts = {(name, level): frame[level] for name, frame in models.items() for level in var.LEVELS}
    tables = run_evaluation(returns, forecasts, vix)

    RESULTS_DIR.mkdir(exist_ok=True)
    main_table = tables.pop(evaluate.VIX_THRESHOLD)
    main_table.to_csv(RESULTS_DIR / "evaluation.csv", index=False, float_format="%.8g")
    sensitivity = pd.concat(
        [table[table.period.isin(["calm", "stress"])].assign(vix_threshold=threshold) for threshold, table in tables.items()]
    )
    sensitivity.to_csv(RESULTS_DIR / "threshold_sensitivity.csv", index=False, float_format="%.8g")
    daily["vix_stress"] = evaluate.vix_stress(vix, returns.index).astype("Int64")
    daily.to_csv(RESULTS_DIR / "var_daily.csv", float_format="%.6f")

    info = {
        "first_return": str(returns.index[0].date()),
        "first_forecast": str(returns.index[var.WARMUP].date()),
        "last_date": str(returns.index[-1].date()),
        "forecast_days": int(len(returns) - var.WARMUP),
        "garch_refits": garch.refits,
        "garch_failed_refits": garch.failed_refits,
        "hmm_refits": hmm.hmm_refits,
        "hmm_failed_refits": hmm.hmm_failed_refits,
        "hmm_fallback_days": int(hmm.fallback.sum()),
        "hmm_stress_days": int((hmm.stress_probability > var.STRESS_THRESHOLD).sum()),
    }
    (RESULTS_DIR / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
