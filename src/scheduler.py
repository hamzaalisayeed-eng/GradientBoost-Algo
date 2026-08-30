"""
src/scheduler.py
----------------
Orchestration loop for Phase 4 live trading.

Runs twice per trading day: 14:30 and 15:30 EST.  At each scheduled run:
    1. Checks whether the market is open today (skips gracefully if not)
    2. Generates signals for all 5 tickers
    3. Submits bracket orders for any Long signals
    4. Exits open positions where the signal has gone neutral or horizon exceeded
    5. Logs every event to logs/trading_log.csv

Usage
-----
    python src/scheduler.py          # waits for the next weekday 13:45 EST auto-launch
    python src/scheduler.py --now    # skips the wait, starts the run loop immediately
                                      # (manual fallback if the auto-launch didn't fire)

Leave the terminal open.  The script sleeps between runs and prints a
heartbeat line so you can confirm it's alive.  Ctrl+C to stop cleanly.

Scheduled run times (EST)
--------------------------
    14:30  — 14:00 bar just closed, 5-bar horizon ends ~19:30 (after close)
    15:30  — 15:00 bar just closed, 5-bar horizon ends next morning
             (positions from this run are exited by the horizon check
              on the following trading day's 14:30 run at the latest)

The 3–5 minute offset past the hour (running at :30 not :00) gives yfinance
time to fully publish the completed bar before we pull features.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytz

from src.execution import (
    get_alpaca_client,
    get_open_positions,
    is_market_open,
    submit_order,
    check_and_exit_positions,
)
from src.signal_generator import generate_all_signals

# ── Configuration ──────────────────────────────────────────────────────────────

# EST hours at which the scheduler fires (must match VALID_SIGNAL_HOURS in signal_generator)
SCHEDULE_HOURS: list[int] = [14, 15]
SCHEDULE_MINUTE_BY_HOUR: dict[int, int] = {14: 35, 15: 35}
# Window around the scheduled time within which a run is allowed to fire.
# Prevents double-firing if the sleep loop drifts slightly.
RUN_WINDOW_MINUTES: int = 2

LOG_PATH = Path("logs/trading_log.csv")

LOG_COLUMNS = [
    "timestamp",        # UTC ISO string of when this log row was written
    "event",            # "signal" | "order_placed" | "position_closed"
    "ticker",
    "signal_direction", # +1, 0, -1
    "raw_pred",         # model output before filters
    "hour_est",         # EST hour of the signal bar
    "order_id",         # Alpaca order ID (empty for signal-only rows)
    "entry_price",      # fill price (populated after order submission)
    "stop_price",       # ATR stop price sent with the order
    "exit_price",       # close price when position exited
    "exit_reason",      # "signal" | "horizon" | ""
    "realized_pnl",     # filled in by monitor.py from Alpaca; empty at log time
    "portfolio_equity", # equity snapshot at time of event
]

EST = pytz.timezone("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Logging helpers ────────────────────────────────────────────────────────────

def _init_log() -> None:
    """Create logs/trading_log.csv with headers if it doesn't exist."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        with open(LOG_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            writer.writeheader()
        logger.info("[scheduler] Created %s", LOG_PATH)


def _log_row(row: dict) -> None:
    """Append one row to trading_log.csv.  Missing keys default to empty string."""
    full_row = {col: row.get(col, "") for col in LOG_COLUMNS}
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writerow(full_row)


def _load_open_trades() -> dict[str, dict]:
    """
    Read trading_log.csv and return a dict of currently open trades.

    A trade is "open" if it has an order_placed row but no corresponding
    position_closed row for the same ticker after the entry timestamp.

    Returns dict: ticker → {entry_time, entry_price, stop_price, order_id}
    """
    if not LOG_PATH.exists():
        return {}

    entries: dict[str, dict] = {}
    closes:  set[str]        = set()   # tickers with a close event after their entry

    with open(LOG_PATH, newline="") as f:
        reader = csv.DictReader(f)
        rows   = list(reader)

    # Process in timestamp order
    for row in rows:
        ticker = row.get("ticker", "")
        event  = row.get("event",  "")

        if event == "order_placed" and ticker:
            entries[ticker] = {
                "entry_time":  row.get("timestamp"),
                "entry_price": row.get("entry_price"),
                "stop_price":  row.get("stop_price"),
                "order_id":    row.get("order_id"),
            }
            # Clear any prior close for this ticker (new entry supersedes it)
            closes.discard(ticker)

        elif event == "position_closed" and ticker:
            closes.add(ticker)

    # Remove tickers that have been closed since their last entry
    return {t: v for t, v in entries.items() if t not in closes}


# ── Scheduling helpers ─────────────────────────────────────────────────────────

def _is_scheduled_run_time(now_est: datetime) -> bool:
    if now_est.hour not in SCHEDULE_MINUTE_BY_HOUR:
        return False
    scheduled_minute = SCHEDULE_MINUTE_BY_HOUR[now_est.hour]
    return scheduled_minute <= now_est.minute < scheduled_minute + RUN_WINDOW_MINUTES


def _seconds_until_next_run(now_est: datetime) -> float:
    candidates = []
    for hour, minute in SCHEDULE_MINUTE_BY_HOUR.items():
        run_time = now_est.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if run_time <= now_est:
            run_time = run_time + timedelta(days=1)
        candidates.append(run_time)

    next_run = min(candidates)
    return max((next_run - now_est).total_seconds(), 1.0)


# ── Single scheduled run ───────────────────────────────────────────────────────

def run_once(client) -> None:
    """
    Execute one full trading cycle:
        1. Check market is open
        2. Generate signals
        3. Log all signals
        4. Submit orders for long signals
        5. Exit positions that should close
    """
    now_utc = datetime.now(timezone.utc)
    now_est = now_utc.astimezone(EST)

    logger.info("=" * 60)
    logger.info("[scheduler] Scheduled run at %s EST", now_est.strftime("%Y-%m-%d %H:%M:%S"))

    # ── 1. Market open check ───────────────────────────────────────────────
    if not is_market_open(client):
        logger.info("[scheduler] Market is closed — skipping this run")
        _log_row({
            "timestamp": now_utc.isoformat(),
            "event":     "signal",
            "ticker":    "ALL",
            "signal_direction": 0,
            "hour_est":  now_est.hour,
        })
        return

    # ── 2. Fetch equity snapshot (used for sizing + logging) ───────────────
    try:
        account = client.get_account()
        equity  = float(account.equity)
    except Exception as exc:
        logger.error("[scheduler] Could not fetch account equity — %s", exc)
        equity = None

    # ── 3. Generate signals ────────────────────────────────────────────────
    logger.info("[scheduler] Generating signals...")
    signals = generate_all_signals()

    if not signals:
        logger.warning("[scheduler] No signals returned — possible data issue")
        return

    # ── 4. Log all signals ─────────────────────────────────────────────────
    for sig in signals:
        _log_row({
            "timestamp":        now_utc.isoformat(),
            "event":            "signal",
            "ticker":           sig["ticker"],
            "signal_direction": sig["direction"],
            "raw_pred":         sig["raw_pred"],
            "hour_est":         sig["hour_est"],
            "portfolio_equity": equity if equity is not None else "",
        })

    # ── 5. Load open trades from log (for exit horizon check) ─────────────
    open_trades = _load_open_trades()
    logger.info("[scheduler] Open trades tracked: %s", list(open_trades.keys()))

    # ── 6. Exit positions that should close ───────────────────────────────
    exit_events = check_and_exit_positions(client, signals, open_trades)

    for evt in exit_events:
        # Try to get exit price from Alpaca order
        exit_price = ""
        try:
            order = client.get_order(evt["order_id"])
            exit_price = order.filled_avg_price or ""
        except Exception:
            pass

        _log_row({
            "timestamp":   now_utc.isoformat(),
            "event":       "position_closed",
            "ticker":      evt["ticker"],
            "exit_reason": evt["exit_reason"],
            "order_id":    evt["order_id"],
            "exit_price":  exit_price,
            "portfolio_equity": equity if equity is not None else "",
        })
        logger.info(
            "[scheduler] %s: logged position close — reason=%s",
            evt["ticker"], evt["exit_reason"],
        )

    # ── 7. Submit orders for long signals ──────────────────────────────────
    long_signals = [s for s in signals if s["direction"] == 1]
    logger.info("[scheduler] Long signals this run: %s", [s["ticker"] for s in long_signals])

    for sig in long_signals:
        ticker = sig["ticker"]

        # Skip if already in an open position for this ticker
        if ticker in open_trades:
            logger.info(
                "[scheduler] %s: already in position — skipping new entry", ticker
            )
            continue

        # Compute ATR stop price: entry - 1.5 × ATR
        atr_stop_price = None
        if sig["bar_close"] is not None and sig["atr"] is not None:
            atr_stop_price = round(sig["bar_close"] - 1.5 * sig["atr"], 2)

        order = submit_order(
            client         = client,
            ticker         = ticker,
            direction      = 1,
            atr_stop_price = atr_stop_price,
        )

        if order is not None:
            _log_row({
                "timestamp":        now_utc.isoformat(),
                "event":            "order_placed",
                "ticker":           ticker,
                "signal_direction": 1,
                "raw_pred":         sig["raw_pred"],
                "hour_est":         sig["hour_est"],
                "order_id":         order.id,
                "entry_price":      getattr(order, "filled_avg_price", "") or "",
                "stop_price":       atr_stop_price if atr_stop_price is not None else "",
                "portfolio_equity": equity if equity is not None else "",
            })
            logger.info(
                "[scheduler] %s: order logged — id=%s  stop=$%.2f",
                ticker, order.id,
                atr_stop_price if atr_stop_price is not None else 0,
            )

    # ── 8. Summary ─────────────────────────────────────────────────────────
    logger.info(
        "[scheduler] Run complete — %d signal(s), %d order(s), %d exit(s)",
        len(signals), len(long_signals), len(exit_events),
    )
    logger.info("=" * 60)


# ── Launch-time gate ────────────────────────────────────────────────────────────
#
# Lets this script be left running (e.g. started at machine boot) without a
# separate OS-level task scheduler.  It just blocks until the next weekday
# 13:45 EST, then hands off to main(), whose own loop already runs forever
# across every subsequent weekday — so this gate only needs to fire once per
# process lifetime, not once per day.

LAUNCH_HOUR: int = 13
LAUNCH_MINUTE: int = 45


def _seconds_until_next_launch(now_est: datetime) -> float:
    """Seconds from now_est until the next weekday LAUNCH_HOUR:LAUNCH_MINUTE EST."""
    launch = now_est.replace(hour=LAUNCH_HOUR, minute=LAUNCH_MINUTE, second=0, microsecond=0)
    if launch <= now_est:
        launch += timedelta(days=1)
    while launch.weekday() >= 5:  # Saturday=5, Sunday=6
        launch += timedelta(days=1)
    return max((launch - now_est).total_seconds(), 1.0)


def _wait_for_launch_time() -> None:
    """Block until the next weekday LAUNCH_HOUR:LAUNCH_MINUTE EST, then return."""
    now_est = datetime.now(timezone.utc).astimezone(EST)
    wait_secs = _seconds_until_next_launch(now_est)
    launch_at = now_est + timedelta(seconds=wait_secs)

    logger.info(
        "[scheduler] Waiting to auto-launch at %s EST (weekdays only)",
        launch_at.strftime("%Y-%m-%d %H:%M:%S"),
    )

    while wait_secs > 0:
        chunk = min(wait_secs, 1800)  # wake at least every 30 min to log a heartbeat
        time.sleep(chunk)
        wait_secs -= chunk
        if wait_secs > 0:
            logger.info(
                "[scheduler] Still waiting to launch — %.0f minute(s) remaining",
                wait_secs / 60,
            )


# ── Main loop ──────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Main scheduler loop.  Runs indefinitely until Ctrl+C.

    Sleeps efficiently between scheduled run windows.  Prints a heartbeat
    every 30 minutes so you can confirm the process is alive.
    """
    _init_log()

    logger.info("[scheduler] Starting — scheduled runs at %s EST",
                [f"{h:02d}:{m:02d}" for h, m in SCHEDULE_MINUTE_BY_HOUR.items()])
    logger.info("[scheduler] Log file: %s", LOG_PATH.resolve())
    logger.info("[scheduler] Press Ctrl+C to stop\n")

    client = get_alpaca_client()

    last_run_hour: int | None = None   # prevents double-firing within the same window
    last_heartbeat             = time.monotonic()

    try:
        while True:
            now_utc = datetime.now(timezone.utc)
            now_est = now_utc.astimezone(EST)

            # ── Heartbeat every 30 minutes ─────────────────────────────────
            if time.monotonic() - last_heartbeat > 1800:
                logger.info(
                    "[scheduler] Heartbeat — %s EST | next runs: %s",
                    now_est.strftime("%H:%M"),
                    [f"{h:02d}:{m:02d}" for h, m in SCHEDULE_MINUTE_BY_HOUR.items()],
                )
                last_heartbeat = time.monotonic()

            # ── Check if it's time to run ──────────────────────────────────
            if _is_scheduled_run_time(now_est):
                # Deduplicate: only fire once per scheduled hour slot
                if last_run_hour != now_est.hour:
                    last_run_hour = now_est.hour
                    try:
                        run_once(client)
                    except Exception as exc:
                        logger.error(
                            "[scheduler] run_once failed — %s", exc, exc_info=True
                        )
                    last_heartbeat = time.monotonic()
            else:
                # Reset so the next occurrence of this hour fires
                if now_est.hour not in SCHEDULE_HOURS:
                    last_run_hour = None

            # ── Sleep until close to next run ──────────────────────────────
            sleep_secs = _seconds_until_next_run(now_est)
            # Wake up 5 seconds before the window to avoid missing it
            sleep_secs = max(sleep_secs - 5, 30)
            # Cap at 60s so heartbeat and dedup logic stay responsive
            sleep_secs = min(sleep_secs, 60)
            time.sleep(sleep_secs)

    except KeyboardInterrupt:
        logger.info("\n[scheduler] Stopped by user.  Log saved to %s", LOG_PATH.resolve())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="QuantAlgo live trading scheduler")
    parser.add_argument(
        "--now",
        action="store_true",
        help=(
            "Skip the weekday 13:45 EST auto-launch wait and start the run loop "
            "immediately. Use this for a manual start after a missed auto-launch "
            "(e.g. the scheduled task didn't fire) — main()'s own loop still only "
            "fires at the normal 14:35/15:35 EST run times."
        ),
    )
    args = parser.parse_args()

    if not args.now:
        _wait_for_launch_time()
    main()
