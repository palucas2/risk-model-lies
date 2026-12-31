"""Score the models on 100 simulated markets and write results/simulation_*.csv."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import data, simulate  # noqa: E402

RESULTS_DIR = data.ROOT / "results"


def main():
    with ProcessPoolExecutor() as pool:
        rows = pd.concat(pool.map(simulate.score_market, simulate.SEEDS), ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    rows.to_csv(RESULTS_DIR / "simulation_markets.csv", index=False, float_format="%.6g")
    summary = simulate.summarise(rows)
    summary.to_csv(RESULTS_DIR / "simulation_summary.csv", index=False, float_format="%.6g")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
