import yfinance as yf
import datetime


def get_bars(ticker: str):
    """
    Pull up to 2 years of 1-hour OHLCV bars using yfinance.
    API credentials are ignored (yfinance requires no authentication).
    Returns a raw DataFrame with lowercase column names.
    """
    end   = datetime.date.today()
    start = end - datetime.timedelta(days=720)  # stays within Yahoo's <730 day limit
    df    = yf.download(ticker, start=start, end=end, interval="1h", auto_adjust=True)

    # Handle MultiIndex columns (flatten if needed)
    if hasattr(df.columns, 'levels'):
        df.columns = df.columns.get_level_values(0)

    # Rename columns to lowercase
    df.columns = df.columns.str.lower()

    print(f"Pulled {len(df)} raw bars for {ticker}")
    return df