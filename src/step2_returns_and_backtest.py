import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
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


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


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
    df = bars.xs(symbol, level=0).sort_index()
    df = df[["open", "high", "low", "close", "volume"]].copy()

    # 1) Daily returns using close-to-close
    df["ret"] = df["close"].pct_change()
    df = df.dropna()

    # 2) Toy strategy: be invested for 3 days, then sit in cash for 2 days, repeat.
    # This just tests our portfolio math.
    hold_days = 3
    cash_days = 2

    cycle = hold_days + cash_days
    idx = np.arange(len(df))
    invested = (idx % cycle) < hold_days
    df["pos"] = invested.astype(float)

    # 3) Portfolio simulation
    initial_capital = 100_000.0
    cost_bps = 0.0  # we add costs later

    # Strategy returns are position * market returns
    df["strat_ret_gross"] = df["pos"].shift(1).fillna(0.0) * df["ret"]

    # Trading cost whenever position changes (0->1 or 1->0)
    trades = df["pos"].diff().abs().fillna(0.0)
    df["cost"] = trades * (cost_bps / 10_000.0)
    df["strat_ret"] = df["strat_ret_gross"] - df["cost"]

    df["equity"] = initial_capital * (1.0 + df["strat_ret"]).cumprod()
    df["buy_hold"] = initial_capital * (1.0 + df["ret"]).cumprod()

    # 4) Metrics
    total_return = df["equity"].iloc[-1] / initial_capital - 1.0
    bh_return = df["buy_hold"].iloc[-1] / initial_capital - 1.0

    daily_mean = df["strat_ret"].mean()
    daily_std = df["strat_ret"].std(ddof=0)
    sharpe = float(np.sqrt(252) * daily_mean / daily_std) if daily_std > 0 else np.nan

    mdd = max_drawdown(df["equity"])

    print(f"Strategy total return: {total_return:.4%}")
    print(f"Buy and hold return:  {bh_return:.4%}")
    print(f"Sharpe (rough):       {sharpe:.3f}")
    print(f"Max drawdown:         {mdd:.4%}")

    # 5) Plot equity curves
    plt.figure()
    plt.plot(df.index, df["equity"], label="Toy strategy")
    plt.plot(df.index, df["buy_hold"], label="Buy and hold")
    plt.title("Equity Curve (SPY) - 2023")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (USD)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
