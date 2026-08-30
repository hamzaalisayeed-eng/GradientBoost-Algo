"""
src/monitor.py
--------------
Performance monitoring for Phase 4 live trading.

Reads trading_log.csv and prints a summary of live performance vs the
Phase 3 backtest benchmarks.  Run this manually at any time:

    python src/monitor.py

Does not connect to Alpaca — reads only the local log file.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path("logs/trading_log.csv")

# Phase 3 backtest benchmarks for comparison
BACKTEST_BENCHMARKS = {
    "SPY": {"return": 13.22, "sharpe": 4.66, "win_rate": 52.11},
    "QQQ": {"return":  9.11, "sharpe": 2.79, "win_rate": 56.76},
    "IWM": {"return": 11.79, "sharpe": 3.38, "win_rate": 56.07},
    "DIA": {"return": 10.86, "sharpe": 3.83, "win_rate": 53.44},
    "GLD": {"return": 18.48, "sharpe": 3.39, "win_rate": 58.25},
}


def print_summary() -> None:
    """
    Read trading_log.csv and print a live performance summary.

    Metrics reported
    ----------------
    - Total signals generated (all tickers, all runs)
    - Total orders placed (long entries)
    - Total positions closed
    - Realized PnL per ticker (from exit price vs entry price in log)
    - Win rate per ticker (closed trades where exit > entry)
    - Comparison against Phase 3 backtest benchmarks
    """
    if not LOG_PATH.exists():
        print(f"  Log file not found: {LOG_PATH}")
        print("  Has the scheduler run yet?")
        return

    with open(LOG_PATH, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("  Log file exists but has no data rows yet.")
        return

    # ── Parse rows by event type ───────────────────────────────────────────
    signal_rows = [r for r in rows if r["event"] == "signal" and r["ticker"] != "ALL"]
    order_rows  = [r for r in rows if r["event"] == "order_placed"]
    close_rows  = [r for r in rows if r["event"] == "position_closed"]

    # ── Match entries to exits for P&L calculation ─────────────────────────
    # For each close event, find the most recent preceding order for the same ticker
    trades: list[dict] = []
    for close in close_rows:
        ticker = close["ticker"]
        # Find the last order for this ticker before this close timestamp
        prior_orders = [
            o for o in order_rows
            if o["ticker"] == ticker and o["timestamp"] <= close["timestamp"]
        ]
        if not prior_orders:
            continue
        entry = prior_orders[-1]

        try:
            entry_price = float(entry["entry_price"]) if entry["entry_price"] else None
            exit_price  = float(close["exit_price"])  if close["exit_price"]  else None
        except (ValueError, TypeError):
            entry_price = exit_price = None

        pnl = None
        won = None
        if entry_price and exit_price:
            pnl = exit_price - entry_price   # per-share PnL
            won = exit_price > entry_price

        trades.append({
            "ticker":      ticker,
            "entry_price": entry_price,
            "exit_price":  exit_price,
            "exit_reason": close["exit_reason"],
            "pnl":         pnl,
            "won":         won,
        })

    # ── Equity snapshots ───────────────────────────────────────────────────
    equity_rows = [r for r in rows if r.get("portfolio_equity")]
    initial_equity = final_equity = None
    if equity_rows:
        try:
            initial_equity = float(equity_rows[0]["portfolio_equity"])
            final_equity   = float(equity_rows[-1]["portfolio_equity"])
        except (ValueError, TypeError):
            pass

    # ── Print summary ──────────────────────────────────────────────────────
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"\n{'═' * 62}")
    print(f"  LIVE TRADING MONITOR  —  {now}")
    print(f"{'═' * 62}")

    print(f"\n  Signals generated : {len(signal_rows)}")
    print(f"  Orders placed     : {len(order_rows)}")
    print(f"  Positions closed  : {len(close_rows)}")

    if initial_equity and final_equity:
        pnl_pct = (final_equity - initial_equity) / initial_equity * 100
        print(f"\n  Starting equity   : ${initial_equity:>10,.2f}")
        print(f"  Current equity    : ${final_equity:>10,.2f}")
        print(f"  Total return      : {pnl_pct:>+9.2f}%")

    # ── Per-ticker breakdown ───────────────────────────────────────────────
    tickers = sorted({t["ticker"] for t in trades} | {r["ticker"] for r in order_rows})

    if tickers:
        print(f"\n  {'─' * 60}")
        print(f"  {'Ticker':<6} {'Trades':>7} {'Closed':>7} {'Wins':>6} {'WinRate':>9} {'Benchmark':>10}")
        print(f"  {'─' * 60}")

        for ticker in tickers:
            ticker_orders = [o for o in order_rows  if o["ticker"] == ticker]
            ticker_trades = [t for t in trades       if t["ticker"] == ticker]
            wins          = [t for t in ticker_trades if t["won"] is True]
            win_rate      = len(wins) / len(ticker_trades) * 100 if ticker_trades else 0.0
            bench_wr      = BACKTEST_BENCHMARKS.get(ticker, {}).get("win_rate", 0)

            wr_str    = f"{win_rate:.1f}%" if ticker_trades else "—"
            bench_str = f"{bench_wr:.1f}%"

            print(
                f"  {ticker:<6} "
                f"{len(ticker_orders):>7} "
                f"{len(ticker_trades):>7} "
                f"{len(wins):>6} "
                f"{wr_str:>9} "
                f"{bench_str:>10}"
            )
    else:
        print("\n  No closed trades yet — win rate available once positions close.")

    # ── Exit reason breakdown ──────────────────────────────────────────────
    if close_rows:
        signal_exits  = sum(1 for r in close_rows if "signal"  in r.get("exit_reason", ""))
        horizon_exits = sum(1 for r in close_rows if "horizon" in r.get("exit_reason", ""))
        stop_exits    = len(close_rows) - signal_exits - horizon_exits

        print(f"\n  Exit reasons:")
        print(f"    Signal neutral : {signal_exits}")
        print(f"    Horizon (5h)   : {horizon_exits}")
        print(f"    Stop loss hit  : {stop_exits}")

    # ── Phase 3 benchmark reminder ────────────────────────────────────────
    print(f"\n  {'─' * 60}")
    print(f"  Phase 3 backtest benchmarks (for reference):")
    print(f"  {'Ticker':<6} {'Return':>8} {'Sharpe':>8} {'WinRate':>9}")
    print(f"  {'─' * 36}")
    for ticker, b in BACKTEST_BENCHMARKS.items():
        print(f"  {ticker:<6} {b['return']:>+7.2f}%  {b['sharpe']:>7.2f}  {b['win_rate']:>8.2f}%")
    print(f"\n  Note: meaningful comparison requires ≥30 days of live data.")
    print(f"{'═' * 62}\n")


if __name__ == "__main__":
    print_summary()