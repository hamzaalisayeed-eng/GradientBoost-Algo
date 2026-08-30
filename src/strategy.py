import pandas as pd
import numpy as np


def opening_range_breakout(df: pd.DataFrame, atr: pd.Series, atr_multiplier: float = 1.5) -> pd.DataFrame:
    """
    Identifies the Opening Range (9:30–10:30 AM EST) for each trading day
    and generates raw long/short signals on subsequent bars.

    Parameters
    ----------
    df             : DataFrame with OHLCV data. Index must be DatetimeIndex in UTC.
    atr            : ATR Series aligned to df's index (from compute_atr)
    atr_multiplier : Stop distance as a multiple of ATR (default 1.5)

    Returns
    -------
    df_out : Copy of df with added columns:
        'orb_high'      — Opening range high for that day (NaN before range is set)
        'orb_low'       — Opening range low for that day
        'orb_long'      — True on bars where close breaks above orb_high
        'orb_short'     — True on bars where close breaks below orb_low
        'stop_long'     — Stop loss price for a long entry
        'stop_short'    — Stop loss price for a short entry
    """

    # --- Step 1: Convert UTC index to EST ---
    # yfinance returns bars timestamped in UTC. Market open is 9:30 AM EST.
    # EST is UTC-5 in winter, UTC-4 during daylight saving (EDT).
    # Using "America/New_York" handles DST automatically — never hardcode -5.
    df_out = df.copy()
    df_out.index = df_out.index.tz_localize("UTC") if df_out.index.tzinfo is None else df_out.index.tz_convert("America/New_York")
    df_out.index = df_out.index.tz_convert("America/New_York")

    # --- Step 2: Tag each bar with its date and hour ---
    df_out["_date"] = df_out.index.date
    df_out["_hour"] = df_out.index.hour
    df_out["_minute"] = df_out.index.minute

    # --- Step 3: Identify opening range bar (9:30 AM bar — one candle sets the range) ---
    # Regardless of bar size, only the first bar of the session defines the range.
    # The mask targets the 9:30 AM EST bar specifically.
    orb_mask = (df_out["_hour"] == 9) & (df_out["_minute"] == 30)
    orb_bars = df_out[orb_mask][["_date", "high", "low"]].copy()
    orb_bars.columns = ["_date", "orb_high", "orb_low"]

    # --- Step 4: Map each day's ORB levels back onto every bar of that day ---
    # We merge on date so every bar knows its day's opening range.
    # The ORB bar itself will have levels populated but is blocked from
    # generating signals in Step 6.
    date_to_orb = orb_bars.set_index("_date")[["orb_high", "orb_low"]]
    df_out = df_out.join(date_to_orb, on="_date")

    # Step 5: Attach ATR to df_out
    # ATR was computed on the original UTC-indexed df, so we re-index it
    # to match df_out's now-EST index by position (the values are the same,
    # only the timezone label changed).
    atr_aligned = atr.values  # strip index, use positional alignment
    df_out["_atr"] = atr_aligned

    # Step 6: Generate signals
    # Conditions for a valid signal bar:
    #   a) The ORB levels exist for that day (orb_high/low are not NaN)
    #   b) We are PAST the opening range bar (hour > 9, or hour == 10+)
    #      — no signal fires on the ORB bar itself
    #   c) Close breaks the range
    post_orb_mask = ~((df_out["_hour"] == 9) & (df_out["_minute"] == 30))
    has_orb = df_out["orb_high"].notna()

    df_out["orb_long"] = (
        has_orb &
        post_orb_mask &
        (df_out["close"] > df_out["orb_high"])
    )

    df_out["orb_short"] = (
        has_orb &
        post_orb_mask &
        (df_out["close"] < df_out["orb_low"])
    )

    # --- Step 7: ATR-based stop levels ---
    df_out["stop_long"]  = df_out["close"] - (atr_multiplier * df_out["_atr"])
    df_out["stop_short"] = df_out["close"] + (atr_multiplier * df_out["_atr"])

    # --- Step 8: Clean up internal columns ---
    df_out.drop(columns=["_date", "_hour", "_minute", "_atr"], inplace=True)

    return df_out


def dow_swing_filter(df: pd.DataFrame, swing_highs: pd.Series, swing_lows: pd.Series) -> pd.Series:
    """
    Labels each bar with its current Dow swing structure based on the sequence
    of the last two confirmed swing highs and swing lows.

    Logic (true Dow Theory — sequential comparison, not rolling average):
        Bullish  : most recent SH > prior SH  AND  most recent SL > prior SL
        Bearish  : most recent SH < prior SH  AND  most recent SL < prior SL
        Neutral  : anything else (mixed or insufficient history)

    Parameters
    ----------
    df           : OHLCV DataFrame (used for High/Low values)
    swing_highs  : Boolean Series from detect_swings(), True at swing high bars
    swing_lows   : Boolean Series from detect_swings(), True at swing low bars

    Returns
    -------
    structure : pd.Series with values 'bullish', 'bearish', or 'neutral'
                aligned to df's index
    """

    length = len(df)
    structure = np.full(length, "neutral", dtype=object)

    # We'll track the last two confirmed swing high prices and swing low prices
    # as we walk forward through the data bar by bar.
    sh_prices = []  # rolling last-2 swing high prices
    sl_prices = []  # rolling last-2 swing low prices

    high_vals = df["high"].values
    low_vals  = df["low"].values

    for i in range(length):

        # If this bar is a confirmed swing high, record its price
        if swing_highs.iloc[i]:
            sh_prices.append(high_vals[i])
            if len(sh_prices) > 2:
                sh_prices.pop(0)  # keep only the last two

        # If this bar is a confirmed swing low, record its price
        if swing_lows.iloc[i]:
            sl_prices.append(low_vals[i])
            if len(sl_prices) > 2:
                sl_prices.pop(0)

        # Need at least 2 of each to make a structural judgment
        if len(sh_prices) < 2 or len(sl_prices) < 2:
            structure[i] = "neutral"
            continue

        prev_sh, last_sh = sh_prices[0], sh_prices[1]
        prev_sl, last_sl = sl_prices[0], sl_prices[1]

        if last_sh > prev_sh and last_sl > prev_sl:
            structure[i] = "bullish"
        elif last_sh < prev_sh and last_sl < prev_sl:
            structure[i] = "bearish"
        else:
            structure[i] = "neutral"

    return pd.Series(structure, index=df.index, name="dow_structure")


# src/strategy.py

def combine_signals(orb_df: pd.DataFrame, dow_structure: pd.Series) -> pd.Series:
    raw = pd.Series('none', index=orb_df.index)

    long_condition  = (orb_df['orb_long'] == True)  & (dow_structure == 'bullish')
    short_condition = (orb_df['orb_short'] == True) & (dow_structure == 'bearish')

    raw[long_condition]  = 'long'
    raw[short_condition] = 'short'

    # First-touch-only filter
    prev = raw.shift(1, fill_value='none')
    filtered = raw.copy()
    filtered[raw == prev] = 'none'

    return filtered