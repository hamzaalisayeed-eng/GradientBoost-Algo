"""
src/features.py
---------------
Converts a clean OHLCV DataFrame into a 13-column ML feature matrix.

Every feature at bar t uses ONLY information available at or before bar t.
No lookahead bias. Call build_features(df) to produce the matrix.

Feature inventory
-----------------
dist_to_or_high_atr  (close - or_high) / ATR  — normalized distance above/below ORB high
dist_to_or_low_atr   (close - or_low)  / ATR
ret_1                1-bar pct return
ret_3                3-bar pct return
ret_5                5-bar pct return
ret_10               10-bar pct return
atr_pct              ATR / close  — current volatility regime
rsi                  14-bar RSI
volume_ratio         volume / 20-bar rolling mean volume
is_bullish_structure 1 if last two confirmed swings show HH + HL  [lagged SWING_N bars]
is_bearish_structure 1 if last two confirmed swings show LH + LL  [lagged SWING_N bars]
price_vs_ema20       (close - EMA-20) / ATR
hour                 EST hour of bar (integer 9–15)
day_of_week          0 = Monday … 4 = Friday
"""

import numpy as np
import pandas as pd

from src.indicators import compute_atr, detect_swings

# ── constants ────────────────────────────────────────────────────────────────

SWING_N   = 5  # bars each side for swing confirmation — must match your strategy
OR_N_BARS = 1  # opening range = first N bars of the day (1 bar = standard ORB convention)


# ── private helpers ──────────────────────────────────────────────────────────

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    14-bar RSI using simple rolling mean for gains and losses.

    At bar t, uses only close[0..t]. No lookahead.

    Note: this is the SMA-smoothed variant, not Wilder's EWM. For a
    feature matrix the exact variant doesn't matter — what matters is
    that it's consistent and backward-looking only.
    """
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs       = avg_gain / avg_loss
    return (100 - (100 / (1 + rs))).rename("rsi")


def _opening_range(df: pd.DataFrame, n_bars: int = OR_N_BARS) -> tuple[pd.Series, pd.Series]:
    """
    Opening range = first n_bars candles of each trading day.

        or_high = max(high of those n bars)
        or_low  = min(low  of those n bars)

    Lookahead status
    ----------------
    The OR is set only for bars AFTER the last opening-range candle closes.
    The OR candles themselves, and any day with ≤ n_bars total bars, are NaN.
    This is strictly correct: we don't know the OR until bar n closes.

    Parameters
    ----------
    df     : OHLCV DataFrame, tz-aware index in America/New_York
    n_bars : how many opening bars define the range (default 1)
    """
    dates       = np.array(df.index.date)           # array of datetime.date objects
    date_series = pd.Series(dates, index=df.index)

    or_high = pd.Series(np.nan, index=df.index, dtype=float, name="or_high")
    or_low  = pd.Series(np.nan, index=df.index, dtype=float, name="or_low")

    for date in np.unique(dates):
        mask   = date_series == date
        day_df = df.loc[mask]

        if len(day_df) <= n_bars:
            # Whole day is inside the opening range — nothing to label after it
            continue

        or_h = day_df["high"].iloc[:n_bars].max()
        or_l = day_df["low"].iloc[:n_bars].min()

        # Only populate bars that come after the last opening-range candle
        cutoff          = day_df.index[n_bars - 1]
        after_or        = mask & (df.index > cutoff)
        or_high[after_or] = or_h
        or_low[after_or]  = or_l

    return or_high, or_low


def _swing_structure(
    df: pd.DataFrame,
    swing_highs: pd.Series,
    swing_lows: pd.Series,
    lag: int,
) -> pd.DataFrame:
    """
    Classify market structure at each bar using confirmed swing points, then
    shift the result forward by `lag` bars to remove lookahead.

    Why the lag?
    ------------
    detect_swings() with n=SWING_N confirms a swing high at bar i only after
    seeing n bars to the right of i — so the confirmation doesn't arrive until
    bar i+n. If we use the swing label at bar i directly, we're implicitly
    peeking at those future bars.

    Shifting the structure series by n bars means: the feature at bar t
    reflects structure that was knowable at bar t, not t+n.

    Structure definitions
    ---------------------
    Bullish  : most recent swing high > prior swing high  (HH)
               AND most recent swing low  > prior swing low   (HL)
    Bearish  : most recent swing high < prior swing high  (LH)
               AND most recent swing low  < prior swing low   (LL)
    Neutral  : all other combinations (mixed signals)

    Returns
    -------
    DataFrame with two int8 columns: is_bullish_structure, is_bearish_structure
    """
    # Price level at confirmed swings, NaN everywhere else
    sh_prices = df["high"].where(swing_highs, other=np.nan)
    sl_prices = df["low"].where(swing_lows,   other=np.nan)

    n_bars    = len(df)
    structure = np.zeros(n_bars, dtype=np.int8)  # 0=neutral, 1=bullish, -1=bearish

    # Track the last two confirmed swing highs and lows
    prev_sh = curr_sh = prev_sl = curr_sl = None

    for i in range(n_bars):
        sh_val = sh_prices.iat[i]   # .iat is faster than .iloc for single scalars
        sl_val = sl_prices.iat[i]

        # A new confirmed swing high appeared at this bar
        if not pd.isna(sh_val):
            prev_sh, curr_sh = curr_sh, float(sh_val)

        # A new confirmed swing low appeared at this bar
        if not pd.isna(sl_val):
            prev_sl, curr_sl = curr_sl, float(sl_val)

        # Need at least two of each before we can classify structure
        if None in (prev_sh, curr_sh, prev_sl, curr_sl):
            continue

        if curr_sh > prev_sh and curr_sl > prev_sl:
            structure[i] = 1    # Higher High + Higher Low → bullish
        elif curr_sh < prev_sh and curr_sl < prev_sl:
            structure[i] = -1   # Lower High  + Lower Low  → bearish
        # else: mixed → remains 0 (neutral)

    s      = pd.Series(structure, index=df.index)
    lagged = s.shift(lag)   # push the label forward so bar t sees t-lag's structure

    return pd.DataFrame({
        "is_bullish_structure": (lagged == 1).astype("int8"),
        "is_bearish_structure": (lagged == -1).astype("int8"),
    }, index=df.index)


# ── public API ───────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full 13-column feature matrix from a clean OHLCV DataFrame.

    Parameters
    ----------
    df : DataFrame with columns [open, high, low, close, volume]
         and a tz-aware DatetimeIndex localized to America/New_York.

         Any extra columns produced by indicators.py (sma_20, ema_12, etc.)
         are harmless — this function only reads what it needs.

         If your index is UTC, convert it first:
             df.index = df.index.tz_convert("America/New_York")

    Returns
    -------
    pd.DataFrame  shape (len(df), 13).

    NaN rows are intentionally NOT dropped here — different callers may want
    to handle them differently. Always call .dropna() before model training.
    """
    close  = df["close"]
    volume = df["volume"]

    # ── 1. ATR — used for normalisation throughout ────────────────────────
    atr = compute_atr(df, period=14)

    # ── 2. Opening range distances ────────────────────────────────────────
    or_high, or_low     = _opening_range(df)
    dist_to_or_high_atr = (close - or_high) / atr
    dist_to_or_low_atr  = (close - or_low)  / atr

    # ── 3. Multi-window returns ───────────────────────────────────────────
    # pct_change(n) at bar t = (close[t] - close[t-n]) / close[t-n]
    # Both endpoints are in the past — no lookahead.
    ret_1  = close.pct_change(1)
    ret_3  = close.pct_change(3)
    ret_5  = close.pct_change(5)
    ret_10 = close.pct_change(10)

    # ── 4. Volatility regime ──────────────────────────────────────────────
    # Normalises ATR to price level so it's comparable across time periods.
    atr_pct = atr / close

    # ── 5. RSI ────────────────────────────────────────────────────────────
    rsi = _rsi(close, period=14)

    # ── 6. Volume ratio ───────────────────────────────────────────────────
    # > 1.0 means above-average volume; < 1.0 means below-average.
    vol_ma_20    = volume.rolling(window=20, min_periods=20).mean()
    volume_ratio = volume / vol_ma_20

    # ── 7. Swing structure (lagged to remove lookahead) ───────────────────
    swing_highs, swing_lows = detect_swings(df, n=SWING_N)
    structure               = _swing_structure(df, swing_highs, swing_lows, lag=SWING_N)

    # ── 8. Price vs EMA-20 ────────────────────────────────────────────────
    # indicators.py has ema_12 and ema_26 but not ema_20, so we compute it here.
    # ewm with adjust=False is causal (each value uses only past data). Safe.
    ema_20         = close.ewm(span=20, adjust=False).mean()
    price_vs_ema20 = (close - ema_20) / atr

    # ── 9. Time features ──────────────────────────────────────────────────
    # GBMs can use raw integers here — no one-hot encoding needed.
    # Hour 9 = 9:30 AM bar, Hour 15 = last bar before close.
    # replace these two lines near the bottom of build_features()
    hour        = pd.Series(df.index.tz_convert("America/New_York").hour,      index=df.index, dtype="int8", name="hour")
    day_of_week = pd.Series(df.index.tz_convert("America/New_York").dayofweek, index=df.index, dtype="int8", name="day_of_week")

    # ── Assemble ──────────────────────────────────────────────────────────
    features = pd.DataFrame({
        "dist_to_or_high_atr":  dist_to_or_high_atr,
        "ret_1":                ret_1,
        "ret_3":                ret_3,
        "ret_5":                ret_5,
        "ret_10":               ret_10,
        "atr_pct":              atr_pct,
        "rsi":                  rsi,
        "volume_ratio":         volume_ratio,
        "is_bearish_structure": structure["is_bearish_structure"],
        "hour":                 hour,
        "day_of_week":          day_of_week,
    }, index=df.index)

    # ── Diagnostics ───────────────────────────────────────────────────────
    print(f"[features] {len(features.columns)} features × {len(features)} bars")
    nan_counts = features.isna().sum()
    if nan_counts.any():
        print(f"[features] NaN counts (expected from warmup periods):\n{nan_counts[nan_counts > 0]}")

    return features