import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame


def must_get(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing env var: {name}")
    return val


def main() -> None:
    load_dotenv()

    api_key = must_get("ALPACA_API_KEY")
    api_secret = must_get("ALPACA_API_SECRET")

    client = StockHistoricalDataClient(api_key, api_secret)

    symbol = "SPY"
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    end = datetime(2024, 1, 1, tzinfo=timezone.utc)

    req = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment="all",
    )

    bars = client.get_stock_bars(req).df

    spy = bars.xs(symbol, level=0).sort_index()
    spy = spy[["open", "high", "low", "close", "volume"]]

    print("\nFirst 5 rows:\n", spy.head())
    print("\nLast 5 rows:\n", spy.tail())

    plt.figure()
    plt.plot(spy.index, spy["close"])
    plt.title("SPY Close Price (Daily)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
