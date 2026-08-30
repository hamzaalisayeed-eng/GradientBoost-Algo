import pandas as pd
import numpy as np


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["sma_20"] = df["close"].rolling(window=20).mean()
    df["sma_50"] = df["close"].rolling(window=50).mean()

    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()

    print(f"Indicators added. Columns: {list(df.columns)}")
    return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average True Range — measures bar-by-bar volatility.
    
    True Range is the greatest of:
      - High - Low
      - |High - Previous Close|
      - |Low  - Previous Close|
    
    ATR is a rolling mean of True Range over `period` bars.
    
    Parameters
    ----------
    df     : DataFrame with 'High', 'Low', 'Close' columns
    period : Lookback window (default 14)
    
    Returns
    -------
    pd.Series of ATR values, same index as df
    """
    high  = df["high"]
    low   = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=period, min_periods=period).mean()
    atr.name = f"ATR_{period}"
    return atr


def detect_swings(df: pd.DataFrame, n: int = 3) -> tuple[pd.Series, pd.Series]:
    """
    Detect swing highs and swing lows using a pivot-point approach.
    
    A bar at index i is a SWING HIGH if:
        df['High'][i] > df['High'][i-n : i]  (all n bars to the left)
        df['High'][i] > df['High'][i+1 : i+n+1]  (all n bars to the right)
    
    A bar at index i is a SWING LOW if the same logic applies to 'Low'.
    
    IMPORTANT: The last n bars will always be NaN / False because we need
    n future bars to confirm a swing. This is correct — live bars can't be
    confirmed yet.
    
    Parameters
    ----------
    df : DataFrame with 'High' and 'Low' columns
    n  : Number of bars on each side required (default 3 → 7-bar window)
    
    Returns
    -------
    swing_highs : Boolean Series, True where a confirmed swing high exists
    swing_lows  : Boolean Series, True where a confirmed swing low exists
    """
    highs = df["high"].values
    lows  = df["low"].values
    length = len(df)

    is_swing_high = np.zeros(length, dtype=bool)
    is_swing_low  = np.zeros(length, dtype=bool)

    # Only check bars that have n bars on both sides
    for i in range(n, length - n):
        left_highs  = highs[i - n : i]
        right_highs = highs[i + 1 : i + n + 1]
        if highs[i] > left_highs.max() and highs[i] > right_highs.max():
            is_swing_high[i] = True

        left_lows  = lows[i - n : i]
        right_lows = lows[i + 1 : i + n + 1]
        if lows[i] < left_lows.min() and lows[i] < right_lows.min():
            is_swing_low[i] = True

    swing_highs = pd.Series(is_swing_high, index=df.index, name=f"SwingHigh_N{n}")
    swing_lows  = pd.Series(is_swing_low,  index=df.index, name=f"SwingLow_N{n}")

    return swing_highs, swing_lows