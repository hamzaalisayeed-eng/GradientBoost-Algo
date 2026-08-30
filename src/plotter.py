import os
import matplotlib.pyplot as plt
import pandas as pd


def plot_ohlcv_with_indicators(df: pd.DataFrame, ticker: str, last_n_bars: int = 500):
    os.makedirs("charts", exist_ok=True)

    plot_df = df.tail(last_n_bars).copy()

    fig, axes = plt.subplots(
        3, 1,
        figsize=(16, 10),
        gridspec_kw={"height_ratios": [4, 1.5, 0.5]},
        sharex=True,
    )
    fig.suptitle(f"{ticker} — 1-Hour OHLCV  (last {last_n_bars} bars)", fontsize=14)

    # Price + moving averages
    ax1 = axes[0]
    ax1.plot(plot_df.index, plot_df["close"],  color="#1f77b4", lw=1.2, label="Close")
    ax1.plot(plot_df.index, plot_df["sma_20"], color="#ff7f0e", lw=1.0, ls="--", label="SMA 20")
    ax1.plot(plot_df.index, plot_df["sma_50"], color="#d62728", lw=1.0, ls="--", label="SMA 50")
    ax1.plot(plot_df.index, plot_df["ema_12"], color="#2ca02c", lw=0.8, alpha=0.7, label="EMA 12")
    ax1.plot(plot_df.index, plot_df["ema_26"], color="#9467bd", lw=0.8, alpha=0.7, label="EMA 26")
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Volume
    ax2 = axes[1]
    ax2.bar(plot_df.index, plot_df["volume"], color="#1f77b4", alpha=0.5, width=0.03)
    ax2.plot(plot_df.index, plot_df["volume"].rolling(20).mean(),
             color="#ff7f0e", lw=1.0, label="Vol SMA 20")
    ax2.set_ylabel("Volume")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Data completeness strip
    ax3 = axes[2]
    ax3.fill_between(plot_df.index, 1, color="#2ca02c", alpha=0.6)
    ax3.set_ylabel("Data", fontsize=7)
    ax3.set_yticks([])

    plt.tight_layout()
    out_path = f"charts/{ticker}_phase1_chart.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved → {out_path}")
