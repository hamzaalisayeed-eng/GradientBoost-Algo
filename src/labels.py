"""
src/labels.py
-------------
Triple-barrier labeling for supervised ML on OHLCV bars.

For each bar t, three barriers are placed:
  Upper  : close[t] + atr_multiplier × ATR[t]   → label +1 if touched first
  Lower  : close[t] - atr_multiplier × ATR[t]   → label -1 if touched first
  Time   : t + horizon bars forward              → label  0 if neither hit

Barrier detection uses the bar's high/low (not just close), which is more
realistic for 30-minute bars where price can touch a level intrabar without
closing there.

The last `horizon` bars always receive NaN — there isn't enough forward data
to evaluate them. Bars in the ATR warmup window also receive NaN.

Reference: López de Prado, "Advances in Financial Machine Learning" (2018), Ch. 3
"""

import numpy as np
import pandas as pd

from src.indicators import compute_atr

# ── defaults ─────────────────────────────────────────────────────────────────

DEFAULT_HORIZON        = 10    # bars (~5 hours on 30-min SPY)
DEFAULT_ATR_MULTIPLIER = 1.0   # barrier width = 1 × ATR
DEFAULT_ATR_PERIOD     = 14    # must match features.py


# ── private core ─────────────────────────────────────────────────────────────

def _triple_barrier(
    df: pd.DataFrame,
    atr: pd.Series,
    horizon: int,
    atr_multiplier: float,
) -> pd.Series:
    """
    Inner loop that computes labels. Separated from the public API so it can
    be called directly if you already have an ATR series.
    """
    close_v = df["close"].values
    high_v  = df["high"].values
    low_v   = df["low"].values
    atr_v   = atr.values

    n      = len(df)
    labels = np.full(n, np.nan, dtype=float)

    # Only evaluate bars where we have a full forward window and a valid ATR.
    # Bars in range [n - horizon, n) are left NaN — not enough future data.
    for t in range(n - horizon):
        if np.isnan(atr_v[t]):
            continue

        upper = close_v[t] + atr_multiplier * atr_v[t]
        lower = close_v[t] - atr_multiplier * atr_v[t]
        label = 0  # default: time barrier (neither hit within horizon)

        for j in range(t + 1, t + horizon + 1):
            hit_upper = high_v[j] >= upper
            hit_lower = low_v[j]  <= lower

            if hit_upper and hit_lower:
                # Both barriers touched within the same bar — a wide-range candle
                # where we can't know from OHLCV alone which was hit first.
                # Resolve by proximity: assign to whichever barrier was closer
                # to close[t] at the time the trade was entered.
                dist_upper = upper - close_v[t]
                dist_lower = close_v[t] - lower
                label = 1 if dist_upper <= dist_lower else -1
                break

            elif hit_upper:
                label = 1
                break

            elif hit_lower:
                label = -1
                break

        # If the inner loop completes without a break, label stays 0 (time barrier)
        labels[t] = label

    return pd.Series(labels, index=df.index, name="label")


# ── public API ────────────────────────────────────────────────────────────────

def build_labels(
    df: pd.DataFrame,
    horizon: int           = DEFAULT_HORIZON,
    atr_multiplier: float  = DEFAULT_ATR_MULTIPLIER,
    atr_period: int        = DEFAULT_ATR_PERIOD,
) -> pd.Series:
    """
    Compute triple-barrier labels for every bar in df.

    Parameters
    ----------
    df             : OHLCV DataFrame, same index as the feature matrix from
                     features.py. Columns: open, high, low, close, volume.
    horizon        : Maximum bars to look forward before the time barrier fires.
                     10 bars × 30 min = ~5 hours on SPY intraday data.
                     Tune this if you want longer or shorter trade windows.
    atr_multiplier : Barrier half-width as a multiple of ATR.
                     1.0 = barriers at ±1 ATR from entry close.
                     Smaller → more +1/-1 labels, fewer 0s (tighter barriers).
                     Larger  → more 0s, fewer directional labels (wider barriers).
    atr_period     : ATR lookback. Should match the value used in features.py
                     so both files are referencing the same volatility estimate.

    Returns
    -------
    pd.Series of float  — values in {-1.0, 0.0, 1.0, NaN}

    NaN rows are NOT dropped here. Call .dropna() downstream before training,
    or align with the feature matrix and drop together so indices stay in sync.
    """
    atr = compute_atr(df, period=atr_period)
    labels = _triple_barrier(df, atr, horizon=horizon, atr_multiplier=atr_multiplier)

    _print_summary(labels)
    return labels


def label_summary(labels: pd.Series) -> None:
    """
    Print class balance diagnostics on an existing label Series.
    Useful for quickly re-checking balance after filtering or slicing.
    """
    _print_summary(labels)


# ── diagnostics ───────────────────────────────────────────────────────────────

def _print_summary(labels: pd.Series) -> None:
    total   = len(labels)
    valid   = labels.dropna()
    n_valid = len(valid)
    n_nan   = total - n_valid

    print(f"\n[labels] {total} total bars | {n_valid} labeled | {n_nan} NaN (warmup + tail)")

    if n_valid == 0:
        print("[labels] No valid labels — check ATR period and horizon vs data length.")
        return

    counts = valid.value_counts().sort_index()
    name_map = {-1.0: "Short  (-1)", 0.0: "Neutral (0)", 1.0: "Long   (+1)"}

    print("\n  Class balance:")
    for val, count in counts.items():
        pct  = 100 * count / n_valid
        name = name_map.get(float(val), str(val))
        bar  = "█" * int(pct / 2)   # visual bar, 2 % per block
        print(f"    {name} : {count:>5}  ({pct:5.1f}%)  {bar}")

    if len(counts) > 1:
        ratio = counts.max() / counts.min()
        print(f"\n  Imbalance ratio (max class / min class): {ratio:.2f}×")
        if ratio > 3:
            print("  ⚠  Significant imbalance — consider class_weight='balanced' in your model.")