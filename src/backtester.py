"""
src/backtester.py
-----------------
Converts walk-forward model predictions into a vectorbt backtest.
Runs one portfolio per ticker, aggregates metrics, and compares
against a buy-and-hold SPY benchmark.
"""

import numpy as np
import pandas as pd
import vectorbt as vbt


# ── Signal builder ─────────────────────────────────────────────────────────────

def build_signals(predictions: pd.Series) -> tuple[pd.Series, pd.Series]:
    long_entries  = predictions == 1
    short_entries = predictions == -1
    return long_entries, short_entries

def compute_atr_stops(
    data: pd.DataFrame,
    atr_multiplier: float = 1.5,
    atr_period: int = 14,
) -> pd.Series:
    """
    Compute ATR-based stop distance for each bar.
    Uses the same formula as labels.py so backtest exits match label assumptions.
    """
    high  = data["high"]
    low   = data["low"]
    close = data["close"]

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(span=atr_period, adjust=False).mean()
    return atr * atr_multiplier


# ── Per-ticker backtest ────────────────────────────────────────────────────────

def run_ticker_backtest(
    ticker:         str,
    data:           pd.DataFrame,
    predictions:    pd.Series,
    atr_multiplier: float = 1.5,
    init_cash:      float = 10_000.0,
) -> dict:
    """
    Run a vectorbt backtest for a single ticker using model predictions as signals.

    Parameters
    ----------
    ticker      : ticker string, used for display only
    data        : OHLCV DataFrame for this ticker, covering the test period
    predictions : model predictions ({-1, 0, +1}) aligned to data's index
    atr_multiplier : must match the value used in labels.py
    init_cash   : starting capital per ticker

    Returns
    -------
    dict of metrics for this ticker
    """
    # Align predictions to data index — only keep rows present in both
    aligned = data.join(predictions.rename("pred"), how="inner")
    aligned = aligned.dropna(subset=["pred", "close", "high", "low"])

    close  = aligned["close"]
    pred   = aligned["pred"]
    stops  = compute_atr_stops(aligned, atr_multiplier=atr_multiplier)

    long_entries, short_entries = build_signals(pred)

    # Stop loss as price distance from entry (vectorbt expects absolute price)
    sl_stop = stops / close  # convert to fraction of price for vectorbt

    # ── Long portfolio ─────────────────────────────────────────────────────────
    pf_long = vbt.Portfolio.from_signals(
        close         = close,
        entries       = long_entries,
        exits         = short_entries | (pred == 0),  # exit on opposing signal or neutral
        sl_stop       = sl_stop,
        init_cash     = init_cash,
        freq          = "1h",
        accumulate    = False,
    )

    # ── Short portfolio ────────────────────────────────────────────────────────
    pf_short = vbt.Portfolio.from_signals(
        close         = close,
        entries       = short_entries,
        exits         = long_entries | (pred == 0),
        sl_stop       = sl_stop,
        short_entries = True,
        init_cash     = init_cash,
        freq          = "1h",
        accumulate    = False,
    )

    # ── Metrics ───────────────────────────────────────────────────────────────
    def extract_metrics(pf, direction):
        trades     = pf.trades.records_readable
        n_trades   = len(trades)

        if n_trades == 0:
            return {
                "direction":    direction,
                "n_trades":     0,
                "total_return": 0.0,
                "sharpe":       np.nan,
                "max_drawdown": 0.0,
                "win_rate":     np.nan,
            }

        win_rate = (trades["PnL"] > 0).mean()

        return {
            "direction":    direction,
            "n_trades":     n_trades,
            "total_return": pf.total_return(),
            "sharpe":       pf.sharpe_ratio(),
            "max_drawdown": pf.max_drawdown(),
            "win_rate":     win_rate,
        }

    return {
    "long":  extract_metrics(pf_long, "long"),
    "short": {"direction": "short", "n_trades": 0,
              "total_return": 0.0, "sharpe": np.nan,
              "max_drawdown": 0.0, "win_rate": np.nan},
    }


# ── Benchmark ─────────────────────────────────────────────────────────────────

def run_benchmark(spy_data: pd.DataFrame, init_cash: float = 10_000.0) -> dict:
    """
    Buy-and-hold SPY for the full test period as a benchmark.
    """
    close = spy_data["close"].dropna()

    pf = vbt.Portfolio.from_holding(close, init_cash=init_cash, freq="1h")

    return {
        "total_return": pf.total_return(),
        "sharpe":       pf.sharpe_ratio(),
        "max_drawdown": pf.max_drawdown(),
    }


# ── Aggregate reporter ─────────────────────────────────────────────────────────

def print_backtest_report(
    ticker_results: dict,
    benchmark:      dict,
) -> None:
    """
    Print a formatted summary of backtest results across all tickers.
    """
    print("\n── Signal Backtest Results ─────────────────────────────────")

    all_returns  = []
    all_sharpes  = []
    all_drawdowns = []
    all_win_rates = []
    total_trades  = 0

    for ticker, result in ticker_results.items():
        for direction in ["long", "short"]:
            m = result[direction]
            if m["n_trades"] == 0:
                continue

            all_returns.append(m["total_return"])
            all_drawdowns.append(m["max_drawdown"])
            total_trades += m["n_trades"]
            if not np.isnan(m["sharpe"]):
                all_sharpes.append(m["sharpe"])
            if not np.isnan(m["win_rate"]):
                all_win_rates.append(m["win_rate"])

            print(
                f"  {ticker:<5} {direction:<6} | "
                f"Trades: {m['n_trades']:>4} | "
                f"Return: {m['total_return']:>+7.2%} | "
                f"Sharpe: {m['sharpe']:>6.2f} | "
                f"MaxDD: {m['max_drawdown']:>7.2%} | "
                f"WinRate: {m['win_rate']:>6.2%}"
            )

    print(f"\n── Aggregate (all tickers, both directions) ────────────────")
    print(f"  Total trades    : {total_trades}")
    print(f"  Mean return     : {np.mean(all_returns):>+7.2%}")
    print(f"  Mean Sharpe     : {np.mean(all_sharpes):>6.2f}")
    print(f"  Mean MaxDD      : {np.mean(all_drawdowns):>7.2%}")
    print(f"  Mean win rate   : {np.mean(all_win_rates):>6.2%}")

    print(f"\n── Buy-and-Hold SPY Benchmark ──────────────────────────────")
    print(f"  Total return    : {benchmark['total_return']:>+7.2%}")
    print(f"  Sharpe ratio    : {benchmark['sharpe']:>6.2f}")
    print(f"  Max drawdown    : {benchmark['max_drawdown']:>7.2%}")