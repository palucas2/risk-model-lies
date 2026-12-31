"""Write sample_data/synthetic_prices.csv: invented prices with calm and stressed spells."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data  # noqa: E402

SEED = 7
DAYS = 1500
DAILY_VOL = {"SPY": 0.010, "EFA": 0.011, "IWM": 0.013, "TLT": 0.008, "GLD": 0.009}
STRESS_MULTIPLIER = 2.5
STAY_PROBABILITY = (0.99, 0.95)  # calm, stress
DEGREES_OF_FREEDOM = 5


def stress_path(rng):
    states = np.zeros(DAYS, dtype=int)
    for day in range(1, DAYS):
        previous = states[day - 1]
        states[day] = previous if rng.random() < STAY_PROBABILITY[previous] else 1 - previous
    return states


def main():
    rng = np.random.default_rng(SEED)
    scale = np.where(stress_path(rng) == 1, STRESS_MULTIPLIER, 1.0)
    unit = np.sqrt((DEGREES_OF_FREEDOM - 2) / DEGREES_OF_FREEDOM)
    shocks = rng.standard_t(DEGREES_OF_FREEDOM, size=(DAYS, len(data.TICKERS))) * unit
    vols = np.array([DAILY_VOL[ticker] for ticker in data.TICKERS])
    returns = 0.0002 + shocks * vols * scale[:, None]
    index = pd.bdate_range("2000-01-03", periods=DAYS, name="date")
    prices = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=index, columns=list(data.TICKERS))
    data.SAMPLE_PATH.parent.mkdir(exist_ok=True)
    prices.to_csv(data.SAMPLE_PATH, float_format="%.4f")


if __name__ == "__main__":
    main()
