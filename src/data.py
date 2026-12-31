"""Price download, cleaning and portfolio returns."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data"  # Yahoo cache, gitignored
SAMPLE_PATH = ROOT / "sample_data" / "synthetic_prices.csv"

DEFAULT_WEIGHTS = {"SPY": 0.40, "EFA": 0.10, "IWM": 0.10, "TLT": 0.30, "GLD": 0.10}
TICKERS = tuple(DEFAULT_WEIGHTS)
VIX_TICKER = "^VIX"  # evaluation only, never a model input

START = "2004-11-18"  # first GLD session
END = "2026-12-31"  # last date included

MARKET_TZ = "America/New_York"
CLOSE_HOUR = 17  # one hour after the close, so the daily bar is final


def clean_prices(prices):
    """Keep the dates where every ETF has a price. Nothing is filled."""
    return prices.sort_index().dropna(how="any")


def drop_unfinished_session(prices, now):
    """Remove today's bar while the New York session is not final."""
    local = now.tz_convert(MARKET_TZ)
    today = local.normalize().tz_localize(None)
    last_final = today if local.hour >= CLOSE_HOUR else today - pd.Timedelta(days=1)
    return prices.loc[prices.index <= last_final]


def portfolio_returns(prices, weights=DEFAULT_WEIGHTS):
    """Daily simple return of a portfolio rebalanced to fixed weights."""
    _check_weights(weights, prices.columns)
    asset_returns = prices[list(weights)].pct_change(fill_method=None).iloc[1:]
    return asset_returns.mul(pd.Series(weights)).sum(axis=1, skipna=False).rename("portfolio")


def _check_weights(weights, available):
    unknown = [ticker for ticker in weights if ticker not in available]
    if unknown:
        raise ValueError(f"No prices for: {unknown}")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Weights must be zero or positive")
    if not np.isclose(sum(weights.values()), 1.0):
        raise ValueError(f"Weights must sum to 1, got {sum(weights.values()):.4f}")


def download_close(tickers):
    """Adjusted closes from Yahoo between START and END."""
    import yfinance as yf

    end_exclusive = pd.Timestamp(END) + pd.Timedelta(days=1)
    raw = yf.download(list(tickers), start=START, end=end_exclusive, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(f"Yahoo returned no data for {list(tickers)}")
    close = raw["Close"][list(tickers)]
    empty = [ticker for ticker in tickers if close[ticker].isna().all()]
    if empty:
        raise RuntimeError(f"Yahoo returned no data for {empty}")
    close.columns.name = None
    close = close.set_axis(pd.to_datetime(close.index).tz_localize(None).rename("date"))
    return drop_unfinished_session(close, pd.Timestamp.now(tz=MARKET_TZ))


def load_sample(path=SAMPLE_PATH):
    """Synthetic prices shipped with the repo. Not market data."""
    return pd.read_csv(path, index_col="date", parse_dates=True)
