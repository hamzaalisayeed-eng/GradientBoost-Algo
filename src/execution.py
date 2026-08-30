"""
src/execution.py
----------------
Alpaca paper trading integration for Phase 4.

Handles all communication with the Alpaca Markets REST API:
    - Authenticating and returning a client
    - Sizing and submitting bracket orders (market entry + ATR stop)
    - Querying open positions
    - Closing positions
    - Checking whether open positions should be exited this bar

Credentials are read from .env:
    ALPACA_API_KEY
    ALPACA_SECRET_KEY

Paper trading base URL: https://paper-api.alpaca.markets

Position sizing
---------------
2% of current portfolio equity per trade.  On a $100,000 paper account this
is $2,000/trade — conservative and appropriate for validating live behaviour
against Phase 3 backtest results.  Max simultaneous exposure across 5 tickers
is 10% of portfolio.

Stop loss
---------
Entry price minus 1.5 × ATR, matching the atr_multiplier=1.5 used in both
Phase 3 labels and the vectorbt backtester.  Attached as a bracket order so
Alpaca links entry and stop — no orphaned stop orders.

Exit horizon
------------
Positions are closed after 5 bars (~5 hours) to mirror the horizon=5 label
used during training.  Holding beyond 5 bars puts you outside the model's
validity window.
"""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timezone, timedelta
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Alpaca client ──────────────────────────────────────────────────────────────

PAPER_BASE_URL = "https://paper-api.alpaca.markets"

# How long a position may remain open before forced exit (must match label horizon)
MAX_HOLD_HOURS = 5


def get_alpaca_client():
    """
    Return an authenticated Alpaca REST client pointed at the paper trading API.

    Reads ALPACA_API_KEY and ALPACA_SECRET_KEY from environment / .env.
    Raises EnvironmentError if either key is missing.
    """
    try:
        import alpaca_trade_api as tradeapi
    except ImportError:
        raise ImportError(
            "alpaca-trade-api is not installed.  Run: pip install alpaca-trade-api"
        )

    api_key    = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise EnvironmentError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env"
        )

    client = tradeapi.REST(
        key_id=api_key,
        secret_key=secret_key,
        base_url=PAPER_BASE_URL,
        api_version="v2",
    )

    logger.info("[execution] Alpaca paper trading client initialised")
    return client


# ── Account helpers ────────────────────────────────────────────────────────────

def get_portfolio_equity(client) -> Optional[float]:
    """
    Return current portfolio equity in USD from the Alpaca account endpoint.

    Used for position sizing — fetched fresh at order time, not cached,
    so each order reflects the current account value.

    Returns None on failure.
    """
    try:
        account = client.get_account()
        equity  = float(account.equity)
        logger.debug("[execution] Portfolio equity: $%.2f", equity)
        return equity
    except Exception as exc:
        logger.error("[execution] get_portfolio_equity failed — %s", exc)
        return None


def is_market_open(client) -> bool:
    """
    Return True if the US equity market is currently open.

    Uses the Alpaca clock endpoint, which is more reliable than computing
    market hours manually (handles early closes, holidays automatically).
    """
    try:
        clock = client.get_clock()
        return bool(clock.is_open)
    except Exception as exc:
        logger.warning("[execution] is_market_open check failed — %s", exc)
        return False


# ── Order submission ───────────────────────────────────────────────────────────

def submit_order(
    client,
    ticker:          str,
    direction:       int,
    atr_stop_price:  Optional[float],
) -> Optional[object]:
    """
    Place a market order with an attached ATR-based stop loss.

    Parameters
    ----------
    client          : authenticated Alpaca REST client
    ticker          : e.g. "SPY"
    direction       : 1 for long (only value that reaches this function;
                      long-only filter in signal_generator ensures this)
    atr_stop_price  : entry_price - 1.5 × ATR.  If None (ATR unavailable),
                      falls back to a plain market order without a stop.

    Position sizing
    ---------------
    qty = floor(equity × 0.02 / latest_price)
    Minimum 1 share — if 2% of equity < share price the order is skipped.

    Returns
    -------
    The Alpaca order object on success, None on failure.
    """
    if direction != 1:
        logger.warning("[execution] submit_order called with direction=%d — only long (1) supported", direction)
        return None

    try:
        # ── 1. Size the position ───────────────────────────────────────────
        equity = get_portfolio_equity(client)
        if equity is None:
            logger.error("[execution] %s: cannot size order — equity unavailable", ticker)
            return None

        # Get latest price from Alpaca (more reliable than yfinance close for
        # order sizing — Alpaca's last trade price matches what you'll fill at)
        latest_trade = client.get_latest_trade(ticker)
        latest_price = float(latest_trade.price)

        trade_value = equity * 0.02                      # 2% of portfolio
        qty         = math.floor(trade_value / latest_price)

        if qty < 1:
            logger.warning(
                "[execution] %s: position too small — 2%% of equity ($%.2f) < share price ($%.2f) — skipping",
                ticker, trade_value, latest_price,
            )
            return None

        logger.info(
            "[execution] %s: sizing %d shares at ~$%.2f (2%% of $%.2f equity)",
            ticker, qty, latest_price, equity,
        )

        # ── 2. Build order parameters ──────────────────────────────────────
        order_kwargs: dict = {
            "symbol":        ticker,
            "qty":           qty,
            "side":          "buy",
            "type":          "market",
            "time_in_force": "day",
        }

        if atr_stop_price is not None and atr_stop_price > 0:
            stop_price = round(atr_stop_price, 2)
            if stop_price >= latest_price:
                logger.warning(
                    "[execution] %s: stop_price ($%.2f) >= entry ($%.2f) — submitting without stop",
                    ticker, stop_price, latest_price,
                )
            else:
                order_kwargs["order_class"] = "oto"
                order_kwargs["stop_loss"]   = {"stop_price": str(stop_price)}
                logger.info(
                    "[execution] %s: OTO order — entry ~$%.2f, stop $%.2f",
                    ticker, latest_price, stop_price,
                )
        else:
            logger.warning(
                "[execution] %s: ATR unavailable — submitting market order without stop",
                ticker,
            )

        # ── 3. Submit ──────────────────────────────────────────────────────
        order = client.submit_order(**order_kwargs)

        logger.info(
            "[execution] %s: order submitted — id=%s  qty=%d  side=buy",
            ticker, order.id, qty,
        )
        return order

    except Exception as exc:
        logger.error("[execution] %s: submit_order failed — %s", ticker, exc, exc_info=True)
        return None


# ── Position management ────────────────────────────────────────────────────────

def get_open_positions(client) -> dict[str, object]:
    """
    Return current open positions as a dict keyed by ticker symbol.

    Each value is an Alpaca Position object with attributes including:
        .symbol         ticker
        .qty            shares held
        .avg_entry_price
        .current_price
        .unrealized_pl
        .unrealized_plpc

    Returns empty dict on failure.
    """
    try:
        positions = client.list_positions()
        return {p.symbol: p for p in positions}
    except Exception as exc:
        logger.error("[execution] get_open_positions failed — %s", exc)
        return {}


def close_position(client, ticker: str, reason: str = "signal") -> Optional[object]:
    """
    Close the full position for a ticker with a market order.

    Parameters
    ----------
    client : authenticated Alpaca REST client
    ticker : e.g. "SPY"
    reason : logged string explaining why the position was closed
             ("signal" = neutral signal; "horizon" = held too long)

    Returns the Alpaca order object on success, None on failure.
    """
    try:
        order = client.close_position(ticker)
        logger.info(
            "[execution] %s: position closed — reason=%s  order_id=%s",
            ticker, reason, order.id,
        )
        return order
    except Exception as exc:
        logger.error("[execution] %s: close_position failed — %s", ticker, exc, exc_info=True)
        return None


def check_and_exit_positions(
    client,
    signals:     list[dict],
    open_trades: dict[str, dict],
) -> list[dict]:
    """
    For each open position, decide whether to exit this bar.

    Exit conditions (either triggers a close):
        1. Signal neutral: current signal for this ticker is 0 (or missing).
        2. Horizon exceeded: position has been open ≥ MAX_HOLD_HOURS hours,
           mirroring the horizon=5 triple-barrier label used in training.

    Parameters
    ----------
    client      : authenticated Alpaca REST client
    signals     : list of signal dicts from generate_all_signals()
    open_trades : dict mapping ticker → trade metadata logged at entry.
                  Expected keys: "entry_time" (UTC datetime), "entry_price".
                  This is maintained by scheduler.py in trading_log.csv and
                  passed in here as a dict built from open log entries.

    Returns
    -------
    List of exit event dicts (one per closed position) for logging:
        {ticker, exit_reason, order_id, exit_time}
    """
    # Build a quick lookup: ticker → direction from current signals
    signal_map = {s["ticker"]: s["direction"] for s in signals}

    open_positions = get_open_positions(client)
    now_utc        = datetime.now(timezone.utc)
    exit_events    = []

    for ticker, position in open_positions.items():
        exit_reason = None

        # ── Check signal condition ─────────────────────────────────────────
        current_direction = signal_map.get(ticker, 0)   # default 0 if ticker missing
        if current_direction != 1:
            exit_reason = "signal"

        # ── Check horizon condition ────────────────────────────────────────
        if exit_reason is None and ticker in open_trades:
            entry_time = open_trades[ticker].get("entry_time")
            if entry_time is not None:
                # entry_time may be a string (read from CSV) — parse if needed
                if isinstance(entry_time, str):
                    entry_time = datetime.fromisoformat(entry_time)
                if entry_time.tzinfo is None:
                    entry_time = entry_time.replace(tzinfo=timezone.utc)

                hours_held = (now_utc - entry_time).total_seconds() / 3600
                if hours_held >= MAX_HOLD_HOURS:
                    exit_reason = f"horizon ({hours_held:.1f}h >= {MAX_HOLD_HOURS}h)"

        if exit_reason is None:
            logger.debug("[execution] %s: holding position (direction=%d)", ticker, current_direction)
            continue

        # ── Exit ───────────────────────────────────────────────────────────
        order = close_position(client, ticker, reason=exit_reason)
        if order is not None:
            exit_events.append({
                "ticker":      ticker,
                "exit_reason": exit_reason,
                "order_id":    order.id,
                "exit_time":   now_utc.isoformat(),
            })

    return exit_events


# ── Manual smoke test ─────────────────────────────────────────────────────────
# Run:  python -m src.execution
# Verifies Alpaca credentials, prints account info, lists any open positions.
# Does NOT submit any orders.

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    print("\n── Execution Smoke Test (read-only) ────────────────────────")
    print("  Connects to Alpaca paper trading API.")
    print("  No orders will be submitted.\n")

    try:
        client = get_alpaca_client()

        # Account status
        account = client.get_account()
        print(f"  Account status : {account.status}")
        print(f"  Portfolio value: ${float(account.portfolio_value):,.2f}")
        print(f"  Buying power   : ${float(account.buying_power):,.2f}")
        print(f"  Equity         : ${float(account.equity):,.2f}")

        # Market clock
        clock = client.get_clock()
        print(f"\n  Market open    : {clock.is_open}")
        print(f"  Next open      : {clock.next_open}")
        print(f"  Next close     : {clock.next_close}")

        # Open positions
        positions = get_open_positions(client)
        if positions:
            print(f"\n  Open positions ({len(positions)}):")
            print(f"  {'Ticker':<8} {'Qty':>6} {'Avg Entry':>12} {'Current':>12} {'Unreal P&L':>12}")
            print(f"  {'─' * 54}")
            for sym, pos in positions.items():
                print(
                    f"  {sym:<8} "
                    f"{float(pos.qty):>6.0f} "
                    f"${float(pos.avg_entry_price):>11.2f} "
                    f"${float(pos.current_price):>11.2f} "
                    f"${float(pos.unrealized_pl):>+11.2f}"
                )
        else:
            print("\n  No open positions.")

        print("\n  ✓ Alpaca connection successful")

    except Exception as e:
        print(f"\n  ✗ Connection failed: {e}")
        print("  Check ALPACA_API_KEY and ALPACA_SECRET_KEY in .env")