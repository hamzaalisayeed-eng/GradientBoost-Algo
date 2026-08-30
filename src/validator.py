import pandas as pd
import numpy as np
from typing import List, Tuple


def walk_forward_split(
    df: pd.DataFrame,
    n_splits: int = 5,
    train_pct: float = 0.6,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Split a multi-ticker DataFrame into sequential walk-forward folds.

    Splits are based on unique timestamps in the DatetimeIndex, not row numbers,
    so all tickers' bars at a given time always land in the same fold.

    Parameters
    ----------
    df : pd.DataFrame
        Combined multi-ticker DataFrame with a DatetimeIndex sorted ascending.
        Must contain a 'ticker' column (metadata) and a 'label' column.
    n_splits : int
        Number of walk-forward folds. Minimum 3.
    train_pct : float
        Fraction of the full timeline used as training data in the FIRST fold.
        Subsequent folds expand the training window proportionally.
        E.g. train_pct=0.6 with n_splits=5 means test windows cover the
        remaining 40% divided into 5 equal chunks.

    Returns
    -------
    List of (train_df, test_df) tuples, one per fold.
    Each tuple contains the raw DataFrame slices including 'ticker' and 'label'.
    Callers are responsible for dropping metadata columns before passing to model.
    """
    if n_splits < 3:
        raise ValueError("n_splits must be at least 3 to produce meaningful validation.")
    if not (0.0 < train_pct < 1.0):
        raise ValueError("train_pct must be between 0 and 1 exclusive.")

    # Work on unique timestamps so multi-ticker rows at the same time stay together
    unique_times = np.array(sorted(df.index.unique()))
    n_times = len(unique_times)

    # The test region spans (1 - train_pct) of the full timeline,
    # divided evenly into n_splits chunks
    test_region_start_idx = int(n_times * train_pct)
    test_region_size = n_times - test_region_start_idx

    if test_region_size < n_splits:
        raise ValueError(
            f"Not enough timestamps in the test region ({test_region_size}) "
            f"to create {n_splits} folds. Reduce n_splits or decrease train_pct."
        )

    # Each test chunk is approximately this many timestamps wide
    chunk_size = test_region_size / n_splits

    folds = []
    for i in range(n_splits):
        # Test window: chunk i within the test region
        test_start_idx = test_region_start_idx + round(i * chunk_size)
        test_end_idx   = test_region_start_idx + round((i + 1) * chunk_size)
        # Guard against off-by-one on the final fold
        if i == n_splits - 1:
            test_end_idx = n_times

        train_cutoff = unique_times[test_start_idx - 1]  # last timestamp in train
        test_start   = unique_times[test_start_idx]
        test_end     = unique_times[test_end_idx - 1]

        train_df = df[df.index <= train_cutoff]
        test_df  = df[(df.index >= test_start) & (df.index <= test_end)]

        # Sanity check — this should never fire, but makes bugs obvious immediately
        assert train_df.index.max() < test_df.index.min(), (
            f"Fold {i+1}: train/test overlap detected. "
            f"Train max: {train_df.index.max()}, Test min: {test_df.index.min()}"
        )

        folds.append((train_df, test_df))

        print(
            f"Fold {i+1}: "
            f"train {train_df.index.min().date()} → {train_df.index.max().date()} "
            f"({len(train_df)} rows) | "
            f"test {test_df.index.min().date()} → {test_df.index.max().date()} "
            f"({len(test_df)} rows)"
        )

    return folds


def get_xy(fold_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and label series y from a fold DataFrame.
    Drops 'ticker' (metadata) and 'label' from X automatically.
    """
    drop_cols = [c for c in ["ticker", "label"] if c in fold_df.columns]
    X = fold_df.drop(columns=drop_cols)
    y = fold_df["label"]
    return X, y