import pandas as pd


OHLCV_COLS = ["open", "high", "low", "close", "volume"]


def clean_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = df.copy()

    # Keep only the columns we need
    keep = [c for c in OHLCV_COLS + ["vwap", "trade_count"] if c in df.columns]
    df = df[keep]

    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"

    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]
    df.dropna(subset=OHLCV_COLS, inplace=True)

    # Drop bars with non-positive price or volume
    price_ok  = (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    volume_ok = df["volume"] > 0
    df = df[price_ok & volume_ok]

    df[OHLCV_COLS] = df[OHLCV_COLS].astype(float)

    print(f"[{ticker}] {len(df)} clean bars after filtering")
    return df
