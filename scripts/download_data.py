"""Download ETF prices and the VIX into data/ (gitignored)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data  # noqa: E402


def main():
    data.CACHE_DIR.mkdir(exist_ok=True)

    raw = data.download_close(data.TICKERS)
    prices = data.clean_prices(raw)
    prices.to_csv(data.CACHE_DIR / "prices.csv")

    vix = data.download_close([data.VIX_TICKER]).dropna()
    vix.to_csv(data.CACHE_DIR / "vix.csv")

    returns = data.portfolio_returns(prices)
    print(f"Raw dates: {len(raw)}, dropped (a price missing): {len(raw) - len(prices)}")
    print(f"Prices: {prices.index[0].date()} to {prices.index[-1].date()}, {len(prices)} days")
    print(f"VIX: {vix.index[0].date()} to {vix.index[-1].date()}, {len(vix)} days")
    print("\nPortfolio returns, first and last days:")
    print(returns.head(3).to_string())
    print(returns.tail(3).to_string())
    print("\nSummary:")
    print(returns.describe().to_string())
    print("\nFive worst days:")
    print(returns.nsmallest(5).to_string())
    print("\nLargest gaps between two sessions (calendar days):")
    print(prices.index.to_series().diff().dt.days.nlargest(3).to_string())


if __name__ == "__main__":
    main()
