# QuantAlgo — A Beginner Algorithmic Trading Project

A hands-on, end-to-end **machine-learning algorithmic trading project in Python**, built while
learning how a systematic trading strategy actually comes together — from raw market data all the
way to placing (paper) trades automatically. It's intentionally a learning project: the goal was to
understand every stage of a quant workflow by building each piece from scratch rather than to run a
profitable production strategy.

The system trades a small basket of liquid ETFs (`SPY`, `QQQ`, `IWM`, `DIA`, `GLD`) on 1-hour bars,
using a classic **Opening Range Breakout + Dow Theory trend structure** idea, then layers a
**LightGBM classifier** on top to filter which breakout signals are actually worth taking.

> ⚠️ **Educational use only.** This is not investment advice and was never run with real money. Any
> API keys that once lived in `.env` are inactive. Do your own research before trading anything.

## What it does

The project is organized as four phases, mirroring how a real quant strategy gets developed:

1. **Data & indicators** — Pulls ~2 years of hourly OHLCV bars from Yahoo Finance (`yfinance`),
   cleans them, and adds moving averages, ATR, RSI, and swing-point detection.
2. **Features & labels** — Engineers a 13-column feature matrix (returns over multiple windows,
   volatility regime, opening-range distances, trend structure, time-of-day) with careful attention
   to **avoiding lookahead bias**, and labels each bar using the **triple-barrier method** (take-profit
   / stop-loss / time barrier scaled by ATR).
3. **Model & backtest** — Trains a **LightGBM** multi-class model (long / neutral / short) inside a
   **walk-forward validation** loop, then runs a realistic backtest with `vectorbt`, including a
   time-of-day signal filter and a buy-and-hold SPY benchmark for comparison.
4. **Live paper trading** — Connects to the **Alpaca** paper-trading API to size positions (2% of
   equity), submit bracket orders with ATR-based stops, manage exits on a fixed holding horizon, and
   log every action. A scheduler runs the loop on a market-hours cadence and a monitor reports live
   performance against the backtest.

## Project structure

```
main.py                 # Phase 1–3 pipeline: build dataset → validate → backtest → feature importance
src/
  data_loader.py        # Fetch hourly bars from yfinance
  cleaner.py            # Clean/normalize OHLCV data
  indicators.py         # Moving averages, ATR, RSI, swing detection
  features.py           # 13-feature matrix (lookahead-safe)
  labels.py             # Triple-barrier labeling
  strategy.py           # Opening Range Breakout + Dow Theory structure
  eda.py                # Exploratory charts (class balance, correlations, etc.)
  validator.py          # Walk-forward train/test splits
  model.py              # LightGBM training, evaluation, feature importance
  backtester.py         # vectorbt backtest + SPY benchmark
  signal_generator.py   # Live model inference + signal filters
  live_data.py          # Live feature vector for the latest completed bar
  execution.py          # Alpaca order sizing, submission, and exits
  scheduler.py          # Live trading orchestration loop
  monitor.py            # Live performance reporting
  plotter.py            # Price/indicator charts
models/                 # Saved trained models (.pkl)
```

## Tech stack

Python · pandas · NumPy · scikit-learn · **LightGBM** · **vectorbt** · **yfinance** ·
**alpaca-trade-api** · matplotlib

## Getting started

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional, for live paper trading) add your Alpaca keys
cp .env.example .env         # then edit .env with your own paper-trading keys

# 4. Run the research pipeline (data → features → walk-forward backtest)
python main.py
```

Live paper trading (Phase 4) additionally requires Alpaca paper-trading credentials in `.env`.
Verify the connection with a read-only smoke test:

```bash
python -m src.execution
```

## Notes & caveats

- Built as a **learning exercise** — the emphasis is on understanding the full pipeline, not on
  live-trading edge or returns.
- `.env`, `data/`, `logs/`, `charts/`, and `venv/` are gitignored. Secrets never belong in the repo.
- Market data comes from Yahoo Finance and is subject to its limits and quirks (e.g. Yahoo caps
  intraday history at under 730 days).
