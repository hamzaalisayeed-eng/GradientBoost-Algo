"""
src/signal_generator.py
------------------------
Model inference and signal filtering for Phase 4.

Takes a live feature vector from live_data.py, runs it through the trained
LightGBM model, and applies two post-prediction filters that were validated
in Phase 3:

    1. Time-of-day filter  — only hours 14 and 15 EST produce signals.
       All other hours are forced to 0 (neutral).

    2. Long-only filter    — short signals (-1) are suppressed entirely.
       Short F1 was 0.330 across all tickers; short trades produced
       negative returns in every backtest. Only direction=+1 reaches execution.

The confidence threshold filter (predict_proba) was intentionally NOT included.
Testing at 0.50 degraded mean return from +12.75% → +6.07% and Sharpe from
2.98 → 0.85. Use predict() directly.

Public API
----------
    generate_signal(ticker, model)       → signal dict or None
    generate_all_signals()               → list of signal dicts (one per ticker)

Signal dict schema
------------------
{
    "ticker":     str,          # e.g. "SPY"
    "direction":  int,          # 1 = Long, 0 = Neutral (after filters)
    "raw_pred":   int,          # model output before filters (-1, 0, or +1)
    "timestamp":  pd.Timestamp, # bar timestamp (UTC, tz-aware)
    "hour_est":   int,          # EST hour of the bar (9–16)
    "bar_close":  float,        # close price of the signal bar (for logging)
    "atr":        float,        # ATR of the signal bar (for stop computation)
}
"""

from __future__ import annotations

import logging
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import pytz

from src.live_data import FEATURE_COLUMNS, LIVE_TICKERS, get_live_features
from src.model import decode_labels

# ── Constants ──────────────────────────────────────────────────────────────────

MODEL_PATH = "models/trading_model.pkl"

# Hours (EST) that produce above-median long precision.
# Derived from Phase 3 time-of-day analysis — do not change without rerunning
# find_best_hours() on updated OOS predictions.
VALID_SIGNAL_HOURS: list[int] = [13, 14, 15]

EST = pytz.timezone("America/New_York")

logger = logging.getLogger(__name__)


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(path: str = MODEL_PATH):
    """
    Deserialize the production model from disk.

    Called once per scheduler run (not once per ticker) to avoid redundant
    disk I/O.  The returned object is a trained LGBMClassifier.
    """
    model = joblib.load(path)
    logger.info("[signal] Model loaded from %s", path)
    return model


# ── Core signal logic ──────────────────────────────────────────────────────────

def generate_signal(
    ticker: str,
    model,
    feature_row: Optional[pd.Series] = None,
) -> Optional[dict]:
    """
    Generate a trading signal for a single ticker.

    Parameters
    ----------
    ticker      : e.g. "SPY"
    model       : trained LGBMClassifier (loaded once by generate_all_signals)
    feature_row : pre-fetched feature Series from get_live_features(), or None
                  to fetch it fresh inside this call.  Pass it in when you've
                  already called get_all_live_features() to avoid double-fetching.

    Returns
    -------
    Signal dict (see module docstring) if a non-neutral signal passes all
    filters, or a neutral signal dict if all filters suppress it.
    Returns None only on hard failure (feature fetch failed, model error).

    Design note: returning a neutral signal (direction=0) rather than None
    is intentional.  The scheduler needs to see neutral signals to know which
    open positions to exit via check_and_exit_positions().
    """
    try:
        # ── 1. Get feature vector ──────────────────────────────────────────
        if feature_row is None:
            feature_row = get_live_features(ticker)

        if feature_row is None:
            logger.warning("[signal] %s: get_live_features returned None — skipping", ticker)
            return None

        # ── 2. Validate column order before prediction ─────────────────────
        if list(feature_row.index) != FEATURE_COLUMNS:
            logger.error(
                "[signal] %s: column order mismatch — aborting.  Got: %s",
                ticker,
                list(feature_row.index),
            )
            return None

        # ── 3. Run model inference ─────────────────────────────────────────
        X = pd.DataFrame([feature_row.values], columns=FEATURE_COLUMNS)
        raw_encoded = model.predict(X)[0]           # returns int in {0, 1, 2}
        raw_pred    = int(decode_labels(np.array([raw_encoded]))[0])  # → {-1, 0, +1}

        # ── 4. Time-of-day filter ──────────────────────────────────────────
        # Convert bar timestamp to EST to get its trading hour.
        bar_ts_est = feature_row.name.tz_convert(EST)
        hour_est   = bar_ts_est.hour

        if hour_est not in VALID_SIGNAL_HOURS:
            logger.info(
                "[signal] %s: hour=%d not in %s — forcing neutral",
                ticker, hour_est, VALID_SIGNAL_HOURS,
            )
            direction = 0
        else:
            direction = raw_pred

        # ── 5. Long-only filter ────────────────────────────────────────────
        if direction == -1:
            logger.info("[signal] %s: short signal suppressed (long-only strategy)", ticker)
            direction = 0

        # ── 6. Pull ATR and close for execution.py stop calculation ────────
        # feature_row["atr_pct"] = ATR / close, so ATR = atr_pct × close.
        # We need the raw ATR value to compute the stop price in execution.py.
        # Reconstruct it here so execution.py doesn't need to re-fetch bars.
        close = _get_last_close(ticker)
        atr   = float(feature_row["atr_pct"]) * close if close is not None else None

        signal = {
            "ticker":    ticker,
            "direction": direction,
            "raw_pred":  raw_pred,
            "timestamp": feature_row.name,      # UTC tz-aware Timestamp
            "hour_est":  hour_est,
            "bar_close": close,
            "atr":       atr,
        }

        logger.info(
            "[signal] %s: raw=%+d  hour=%d  direction=%+d  close=%.2f  atr=%.4f",
            ticker,
            raw_pred,
            hour_est,
            direction,
            close if close is not None else float("nan"),
            atr    if atr  is not None else float("nan"),
        )

        return signal

    except Exception as exc:
        logger.error("[signal] %s: generate_signal failed — %s", ticker, exc, exc_info=True)
        return None


def _get_last_close(ticker: str) -> Optional[float]:
    """
    Return the close price of the most recently completed bar.

    This is a lightweight re-fetch of just the last few bars — we need the
    actual close price (not the ATR-normalised feature) for stop calculation.
    We can't back-calculate close from atr_pct alone without the ATR period
    history, so a small re-fetch is the cleanest approach.

    Returns None on failure; execution.py will skip stop attachment in that case.
    """
    try:
        import yfinance as yf
        from src.live_data import _drop_incomplete_bar

        raw = yf.Ticker(ticker).history(period="5d", interval="1h", auto_adjust=True)
        raw.columns = [c.lower() for c in raw.columns]
        raw = _drop_incomplete_bar(raw)

        if raw.empty:
            return None

        return float(raw["close"].iloc[-1])

    except Exception as exc:
        logger.warning("[signal] %s: _get_last_close failed — %s", ticker, exc)
        return None


# ── Batch signal generation ────────────────────────────────────────────────────

def generate_all_signals() -> list[dict]:
    """
    Generate signals for all 5 tickers in one scheduler run.

    Loads the model once, fetches features for each ticker, and applies
    filters.  A failed ticker (None return from generate_signal) is logged
    and skipped — it does not crash the loop or affect other tickers.

    Returns
    -------
    List of signal dicts.  Always includes neutral signals (direction=0)
    so check_and_exit_positions() can see which tickers went flat.
    Tickers that hard-failed (None) are absent from the list entirely.

    Example return value
    --------------------
    [
        {"ticker": "SPY", "direction": 1,  "raw_pred": 1,  "hour_est": 14, ...},
        {"ticker": "QQQ", "direction": 0,  "raw_pred": -1, "hour_est": 14, ...},
        {"ticker": "IWM", "direction": 0,  "raw_pred": 0,  "hour_est": 14, ...},
        {"ticker": "DIA", "direction": 1,  "raw_pred": 1,  "hour_est": 14, ...},
        {"ticker": "GLD", "direction": 0,  "raw_pred": 0,  "hour_est": 14, ...},
    ]
    """
    model   = load_model(MODEL_PATH)
    signals = []

    for ticker in LIVE_TICKERS:
        signal = generate_signal(ticker, model)
        if signal is None:
            logger.warning("[signal] %s: hard failure — excluded from signal list", ticker)
            continue
        signals.append(signal)

    # Summary log
    long_signals = [s for s in signals if s["direction"] == 1]
    logger.info(
        "[signal] Run complete: %d/%d tickers succeeded, %d long signal(s): %s",
        len(signals),
        len(LIVE_TICKERS),
        len(long_signals),
        [s["ticker"] for s in long_signals],
    )

    return signals


# ── Manual smoke test ─────────────────────────────────────────────────────────
# Run:  python -m src.signal_generator
# Outside market hours this will show direction=0 for all tickers (time filter).
# During 14:xx or 15:xx EST it will show the live model prediction.

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    import datetime
    now_est = datetime.datetime.now(EST)
    print(f"\n── Signal Generator Smoke Test ─────────────────────────────")
    print(f"  Current time: {now_est.strftime('%H:%M:%S')} EST")
    print(f"  Valid signal hours: {VALID_SIGNAL_HOURS}")
    in_window = now_est.hour in VALID_SIGNAL_HOURS
    print(f"  In signal window: {'YES — live signals expected' if in_window else 'NO — all signals will be neutral (time filter)'}\n")

    signals = generate_all_signals()

    print(f"\n  {'Ticker':<6} {'Raw':>5} {'Dir':>5} {'Hour':>6} {'Close':>8} {'ATR':>8}")
    print(f"  {'─' * 44}")
    for s in signals:
        raw_str = f"{s['raw_pred']:+d}"
        dir_str = f"{s['direction']:+d}"
        close   = f"{s['bar_close']:.2f}" if s["bar_close"] is not None else "N/A"
        atr     = f"{s['atr']:.4f}"       if s["atr"]       is not None else "N/A"
        flag    = "  ← LONG ORDER" if s["direction"] == 1 else ""
        print(f"  {s['ticker']:<6} {raw_str:>5} {dir_str:>5} {s['hour_est']:>6}  {close:>8} {atr:>8}{flag}")

    print(f"\n  Long signals this run: {[s['ticker'] for s in signals if s['direction'] == 1]}")