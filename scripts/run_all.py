"""Regenerate results/ from the cached prices in data/."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data, evaluate, pipeline  # noqa: E402

RESULTS_DIR = data.ROOT / "results"
SENSITIVITY_THRESHOLDS = (20, 30)


def load_cache(name):
    path = data.CACHE_DIR / name
    if not path.exists():
        raise SystemExit(f"No cached {name}. Run scripts/download_data.py first.")
    return pd.read_csv(path, index_col="date", parse_dates=True)


def main():
    returns = data.portfolio_returns(load_cache("prices.csv"))
    vix = load_cache("vix.csv")[data.VIX_TICKER]
    daily, info = pipeline.build_daily(returns)

    table = pipeline.score(daily, vix)
    sensitivity = []
    for threshold in SENSITIVITY_THRESHOLDS:
        other = pipeline.score(daily, vix, threshold)
        sensitivity.append(other[other.period.isin(["calm", "stress"])].assign(vix_threshold=threshold))
    daily["vix_stress"] = evaluate.vix_stress(vix, returns.index).astype("Int64")

    RESULTS_DIR.mkdir(exist_ok=True)
    daily.to_csv(RESULTS_DIR / "var_daily.csv", float_format="%.6f")
    table.to_csv(RESULTS_DIR / "evaluation.csv", index=False, float_format="%.8g")
    pd.concat(sensitivity).to_csv(RESULTS_DIR / "threshold_sensitivity.csv", index=False, float_format="%.8g")
    (RESULTS_DIR / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
