"""
src/live_data.py
----------------
Live data pipeline for Phase 4.

Pulls a rolling window of recent 1-hour bars from yfinance, runs them through
the same preprocessing and feature-engineering steps used during training, and
returns a single correctly-ordered feature vector for the latest *completed* bar.

Design principles
-----------------
1.  Reuse — calls the same functions as the training pipeline (clean_ohlcv,
    add_moving_averages, build_features) so live and backtest features are
    numerically identical given the same input bars.

2.  No training data contamination — never reads or writes
    data/processed/all_tickers_features.csv.

3.  Bar-timing safety — yfinance 1h bars have a small but real latency; the
    current (partially-formed) bar is always dropped; the returned row is the
    most recently *closed* bar only.

4.  Column order is enforced — an explicit assertion fires if build_features()
    ever returns columns in the wrong order, catching regressions before they
    reach model.predict().

5.  Warmup satisfied — 100 bars is the minimum pull; real requirements are:
        RSI          → 14 bars
        SMA-50       → 50 bars  (used inside add_moving_averages)
        volume_ratio → 20 bars
        swing detect → 2×SWING_N+1 = 11 bars
    100 bars leaves a comfortable safety margin.

6.  Fail-gracefully — every network/parsing step is wrapped in try/except so
    a single ticker failure never crashes generate_all_signals().
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import pytz
import yfinance as yf

from src.cleaner import clean_ohlcv
from src.features import build_features
from src.indicators import add_moving_averages

# ── Constants ──────────────────────────────────────────────────────────────────

# Must match features.py exactly — this is the contract with model.predict()
FEATURE_COLUMNS: list[str] = [
    "dist_to_or_high_atr",
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "atr_pct",
    "rsi",
    "volume_ratio",
    "is_bearish_structure",
    "hour",
    "day_of_week",
]

# How many 1-hour bars to pull on every call.
# Large enough to satisfy all indicator warmup periods with margin.
WARMUP_BARS = 100

# Tickers the live system trades (must match training set)
LIVE_TICKERS: list[str] = ["SPY", "QQQ", "IWM", "DIA", "GLD"]

EST = pytz.timezone("America/New_York")

logger = logging.getLogger(__name__)


# ── Bar fetching ───────────────────────────────────────────────────────────────

def _fetch_raw_bars(ticker: str, n_bars: int = WARMUP_BARS) -> pd.DataFrame:
    """
    Pull the most recent `n_bars` 1-hour bars from yfinance.

    yfinance's '1h' interval supports up to ~730 calendar days of history.
    We use period='60d' which safely covers 100 trading hours (≈ 13 trading
    days × ~7 bars/day = ~90 bars minimum; 60 calendar days = ~42 trading days
    = ~290 bars — well above the 100 we need).

    Returns raw DataFrame with DatetimeIndex.  Raises on empty result.
    """
    ticker_obj = yf.Ticker(ticker)
    raw = ticker_obj.history(period="60d", interval="1h", auto_adjust=True)

    if raw.empty:
        raise ValueError(f"[live_data] yfinance returned empty DataFrame for {ticker}")

    # Standardise column names to lowercase (yfinance capitalises them)
    raw.columns = [c.lower() for c in raw.columns]

    # Keep only the last n_bars rows (already sorted oldest→newest by yfinance)
    raw = raw.tail(n_bars)

    logger.debug("[live_data] %s: fetched %d raw bars, last ts=%s", ticker, len(raw), raw.index[-1])
    return raw


def _drop_incomplete_bar(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove the most recent bar if it is still forming (i.e. its candle period
    has not yet closed).

    A 1-hour bar that opens at 14:00 EST closes at 15:00 EST.  The bar is
    complete once its timestamp is at least 1 hour in the past.

    yfinance sometimes includes a partially-formed bar at the end of the
    returned window.  Using its close price as a feature would be lookahead.

    Strategy
    --------
    Compare the last bar's open timestamp to now.  If less than 60 minutes
    have elapsed since that bar opened, the bar is still live → drop it.
    We add a 5-minute buffer (65-minute threshold) to account for yfinance
    reporting latency noted in the project spec.
    """
    if df.empty:
        return df

    now_utc = datetime.now(timezone.utc)
    last_ts = df.index[-1]

    # Ensure last_ts is tz-aware for comparison
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")

    elapsed_minutes = (now_utc - last_ts).total_seconds() / 60

    # 65 = 60 min candle duration + 5 min yfinance latency buffer
    if elapsed_minutes < 65:
        logger.debug(
            "[live_data] Dropping last bar (ts=%s, elapsed=%.1f min < 65 — still forming)",
            last_ts,
            elapsed_minutes,
        )
        df = df.iloc[:-1]

    return df


# ── Feature generation ─────────────────────────────────────────────────────────

def get_live_features(ticker: str) -> Optional[pd.Series]:
    """
    Return a single-row feature vector for the latest completed bar of `ticker`.

    The returned Series has exactly the 11 columns in FEATURE_COLUMNS, in that
    order.  The index of the Series is the bar's timestamp.

    Returns None if any step fails (network error, insufficient data, NaN
    after feature engineering, column mismatch).

    Usage
    -----
        row = get_live_features("SPY")
        if row is not None:
            X = row.values.reshape(1, -1)
            pred = model.predict(X)
    """
    try:
        # ── 1. Fetch raw bars ──────────────────────────────────────────────
        raw = _fetch_raw_bars(ticker, n_bars=WARMUP_BARS)

        # ── 2. Drop the live (still-forming) candle ────────────────────────
        raw = _drop_incomplete_bar(raw)

        if len(raw) < 60:
            # Need enough bars to satisfy all warmup periods after dropping NaNs
            logger.warning(
                "[live_data] %s: only %d bars after dropping live candle — insufficient for warmup",
                ticker,
                len(raw),
            )
            return None

        # ── 3. Clean OHLCV (UTC DatetimeIndex, normalised columns) ─────────
        data = clean_ohlcv(raw, ticker)

        # ── 4. Add moving averages (SMA-20/50, EMA-12/26 — needed by features) ──
        data = add_moving_averages(data)

        # ── 5. Build feature matrix via the shared feature pipeline ────────
        features = build_features(data)

        # ── 6. Drop NaN rows produced by warmup periods ────────────────────
        features = features.dropna()

        if features.empty:
            logger.warning("[live_data] %s: all rows are NaN after feature engineering", ticker)
            return None

        # ── 7. Extract the last row — this is the latest completed bar ─────
        last_row = features.iloc[-1]

        # ── 8. Enforce column order (non-negotiable contract with the model) ──
        # Any reordering or missing column would silently corrupt predictions.
        try:
            last_row = last_row[FEATURE_COLUMNS]
        except KeyError as e:
            logger.error(
                "[live_data] %s: feature column missing — %s.  "
                "Expected: %s  Got: %s",
                ticker,
                e,
                FEATURE_COLUMNS,
                last_row.index.tolist(),
            )
            return None

        assert list(last_row.index) == FEATURE_COLUMNS, (
            f"[live_data] {ticker}: column order mismatch!\n"
            f"  expected: {FEATURE_COLUMNS}\n"
            f"  got:      {list(last_row.index)}"
        )

        # ── 9. Sanity-check the bar timestamp ─────────────────────────────
        bar_ts_est = last_row.name.tz_convert(EST)
        logger.info(
            "[live_data] %s: feature row ready — bar timestamp %s EST",
            ticker,
            bar_ts_est.strftime("%Y-%m-%d %H:%M"),
        )

        return last_row

    except Exception as exc:
        logger.error("[live_data] %s: get_live_features failed — %s", ticker, exc, exc_info=True)
        return None


# ── Batch helper (used by signal_generator.py) ────────────────────────────────

def get_all_live_features() -> dict[str, Optional[pd.Series]]:
    """
    Call get_live_features() for every ticker in LIVE_TICKERS.

    Returns a dict mapping ticker → feature row (or None on failure).
    A failed ticker does not affect others.

    Example
    -------
        features = get_all_live_features()
        for ticker, row in features.items():
            if row is not None:
                print(ticker, row["hour"])
    """
    results: dict[str, Optional[pd.Series]] = {}
    for ticker in LIVE_TICKERS:
        results[ticker] = get_live_features(ticker)
    return results


# ── Manual smoke test ─────────────────────────────────────────────────────────
# Run:  python -m src.live_data
# Expected output: one feature row per ticker, 11 columns, no NaN values.

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    print("\n── Live Feature Smoke Test ─────────────────────────────────")
    print(f"  Expected columns ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}\n")

    for ticker in LIVE_TICKERS:
        row = get_live_features(ticker)
        if row is None:
            print(f"  {ticker:<5}  ✗  get_live_features returned None")
            continue

        bar_est = row.name.tz_convert(EST).strftime("%Y-%m-%d %H:%M")
        nan_count = row.isna().sum()

        status = "✓" if nan_count == 0 else f"✗ {nan_count} NaN(s)"
        print(f"  {ticker:<5}  {status}  bar={bar_est}  hour={int(row['hour'])}  "
              f"rsi={row['rsi']:.1f}  ret_1={row['ret_1']:.4f}")

    print("\n  Column order assertion passed for all successful tickers.")