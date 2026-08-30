import numpy as np
import pandas as pd
from src.data_loader import get_bars
from src.cleaner import clean_ohlcv
from src.indicators import add_moving_averages
from src.features import build_features
from src.labels import build_labels
from src.eda import run_eda
from src.validator import walk_forward_split, get_xy
from src.validator import walk_forward_split, get_xy
from src.backtester import run_ticker_backtest, run_benchmark, print_backtest_report
from src.model import train_model, evaluate_model, save_model, plot_feature_importance

TICKERS = ["SPY", "QQQ", "IWM", "DIA", "GLD"]

def build_ticker_dataset(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full pipeline for a single ticker.
    Returns (combined_df, ohlcv_df) — features+labels and raw OHLCV separately.
    """
    raw  = get_bars(ticker)
    data = clean_ohlcv(raw, ticker)
    data = add_moving_averages(data)

    features = build_features(data)
    labels   = build_labels(data, horizon=5, atr_multiplier=1.5)

    combined = pd.concat([features, labels], axis=1).dropna()
    combined["ticker"] = ticker

    # Keep raw OHLCV aligned to the same rows that survived dropna
    ohlcv = data[["open", "high", "low", "close", "volume"]].loc[combined.index]

    return combined, ohlcv

def find_best_hours(oos_pred_df: pd.DataFrame, master: pd.DataFrame) -> list[int]:
    """
    Find hours where the model's Long predictions are most accurate.
    Compares predictions against actual labels grouped by EST hour.
    """
    # Get actual labels aligned to OOS predictions
    actual = master.loc[oos_pred_df.index, "label"] if False else None

    # Extract EST hour from the UTC index
    oos_pred_df = oos_pred_df.copy()
    oos_pred_df["hour"] = oos_pred_df.index.tz_convert("US/Eastern").hour

    # For each hour, compute long precision
    # (how often a Long prediction was actually a Long label)
    hour_stats = []
    for hour, group in oos_pred_df.groupby("hour"):
        long_preds   = group[group["pred"] == 1]
        n_long_preds = len(long_preds)
        if n_long_preds < 10:   # skip hours with too few predictions to be meaningful
            continue
        precision = (long_preds["actual"] == 1).mean()
        hour_stats.append({
            "hour":      hour,
            "precision": precision,
            "n_preds":   n_long_preds,
        })

    hour_df = pd.DataFrame(hour_stats).sort_values("precision", ascending=False)

    print("\n── Long Precision by Hour (EST) ────────────────────────────")
    print(f"  {'Hour':<8} {'Precision':>10} {'N Predictions':>15}")
    print(f"  {'─' * 36}")
    for _, row in hour_df.iterrows():
        bar = "█" * int(row["precision"] * 40)
        print(f"  {int(row['hour']):02d}:30    {row['precision']:>10.3f} {int(row['n_preds']):>15}  {bar}")

    # Keep hours above the median precision
    median_precision = hour_df["precision"].median()
    best_hours = hour_df[hour_df["precision"] > median_precision]["hour"].tolist()
    print(f"\n  Median precision: {median_precision:.3f}")
    print(f"  Best hours (above median): {sorted(best_hours)}")

    return best_hours

def main():
    all_frames = []
    all_ohlcv  = {}   # ticker → raw OHLCV DataFrame

    for ticker in TICKERS:
        print(f"Processing {ticker}...")
        df, ohlcv = build_ticker_dataset(ticker)
        print(f"  {ticker}: {len(df)} rows after dropna")
        all_frames.append(df)
        all_ohlcv[ticker] = ohlcv

    master = pd.concat(all_frames).sort_index()
    
    print(f"\nCombined dataset: {master.shape[0]} rows × {master.shape[1]} columns")
    print(f"Tickers: {master['ticker'].value_counts().to_dict()}")
    
    # Class balance check
    label_counts = master["label"].value_counts().sort_index()
    print(f"\nClass balance (combined):")
    print(label_counts)
    print(f"Imbalance ratio (long/neutral): {label_counts.get(1,0) / label_counts.get(0,1):.2f}×")
    
    # Save
    master.to_csv("data/processed/all_tickers_features.csv")
    print("\nSaved to data/processed/all_tickers_features.csv")
    

    print("\n── Walk-Forward Splits ─────────────────────────────────────")
    folds = walk_forward_split(master, n_splits=5, train_pct=0.6)

    # Spot-check fold 1
    train_df, test_df = folds[0]
    X_train, y_train = get_xy(train_df)
    X_test,  y_test  = get_xy(test_df)
    print(f"\nFold 1 X_train shape: {X_train.shape}")
    print(f"Fold 1 X_test shape:  {X_test.shape}")
    print(f"Fold 1 y_train distribution:\n{y_train.value_counts().sort_index()}")
    print(f"Fold 1 y_test distribution:\n{y_test.value_counts().sort_index()}")
    
    # Re-run EDA on combined data (ticker column excluded automatically inside run_eda)
    X = master.drop(columns=["label", "ticker"])
    y = master["label"]
    run_eda(X, y, output_dir="charts/eda")

    print("\n── Model Smoke Test (Fold 1 only) ──────────────────────────")
    train_df, test_df = folds[0]
    X_train, y_train = get_xy(train_df)
    X_test,  y_test  = get_xy(test_df)

    model = train_model(X_train, y_train)   # no val set, use full training fold
    metrics = evaluate_model(model, X_test, y_test, fold=1)
    save_model(model, "models/trading_model_fold1.pkl")
    ####### Full walk forward loop #######
    print("\n── Walk-Forward Splits ─────────────────────────────────────")
    folds = walk_forward_split(master, n_splits=5, train_pct=0.6)

    print("\n── Walk-Forward Backtest ───────────────────────────────────")

    # Storage for aggregation
    all_metrics = []

    for i, (train_df, test_df) in enumerate(folds):
        fold_num = i + 1
        X_train, y_train = get_xy(train_df)
        X_test,  y_test  = get_xy(test_df)
        model   = train_model(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, fold=fold_num)
        all_metrics.append(metrics)

    # Save the final fold's model as the production model
    # (trained on the most data — largest training window)
    save_model(model, "models/trading_model.pkl")
    
    print("\n── Building Out-of-Sample Predictions ──────────────────────")

    oos_frames = []
    for i, (train_df, test_df) in enumerate(folds):
        X_train, y_train = get_xy(train_df)
        X_test,  y_test  = get_xy(test_df)
        fold_model = train_model(X_train, y_train)

        y_pred_enc = fold_model.predict(X_test)
        y_pred = pd.Series(
            np.vectorize({0: -1, 1: 0, 2: 1}.get)(y_pred_enc),
            index=X_test.index,
            name="pred",
        )

        # Attach ticker metadata so we can filter per ticker correctly
        fold_preds = pd.DataFrame({
            "pred":   y_pred,
            "ticker": test_df["ticker"],
            "actual": y_test,             # actual labels, already ticker-aligned
        })
        oos_frames.append(fold_preds)

    oos_pred_df = pd.concat(oos_frames).sort_index()

    print(f"  Out-of-sample predictions: {len(oos_pred_df)} bars")
    print(f"  Period: {oos_pred_df.index.min()} → {oos_pred_df.index.max()}")

    # ── Time-of-day filter ─────────────────────────────────────────────────────
    print("\n── Time-of-Day Filter ────────────────────────────────────────")
    best_hours   = find_best_hours(oos_pred_df, master)
    hour_series  = oos_pred_df.index.tz_convert("US/Eastern").hour
    hour_mask    = pd.Series(hour_series, index=oos_pred_df.index).isin(best_hours)
    oos_pred_df["pred"] = oos_pred_df["pred"].where(hour_mask, other=0)

    print(f"\n  Predictions after time filter: {(oos_pred_df['pred'] != 0).sum()} active signals")
    print(f"  Predictions zeroed out: {(oos_pred_df['pred'] == 0).sum()} bars")
    
    # ── Run backtest per ticker ────────────────────────────────────────────────
    print("\n── Running Per-Ticker Backtests ─────────────────────────────")

    ticker_results = {}
    spy_test_data  = None

    for ticker in TICKERS:
        oos_start = oos_pred_df.index.min()
        oos_end   = oos_pred_df.index.max()

        # Filter predictions to this ticker only — fixes the cross-ticker bleed
        ticker_pred = oos_pred_df[oos_pred_df["ticker"] == ticker]["pred"]
        ticker_pred = ticker_pred.loc[oos_start:oos_end]

        ticker_ohlcv = all_ohlcv[ticker].loc[oos_start:oos_end]

        result = run_ticker_backtest(
            ticker         = ticker,
            data           = ticker_ohlcv,
            predictions    = ticker_pred,
            atr_multiplier = 1.5,
        )
        ticker_results[ticker] = result

        if ticker == "SPY":
            spy_test_data = ticker_ohlcv

        print(f"  {ticker} done")

    # ── Benchmark ──────────────────────────────────────────────────────────────
    benchmark = run_benchmark(spy_test_data)

    # ── Report ─────────────────────────────────────────────────────────────────
    print_backtest_report(ticker_results, benchmark)

    # ── Aggregate metrics across folds ────────────────────────────────
    print("\n── Aggregate Results (mean ± std across 5 folds) ───────────")

    accuracies = [m["accuracy"] for m in all_metrics]
    print(f"\n  Accuracy:  {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")

    print(f"\n  {'Class':<10} {'F1 Mean':>10} {'F1 Std':>10} {'Prec Mean':>12} {'Rec Mean':>10}")
    print(f"  {'─' * 55}")

    for label, name in [(-1, "Short"), (0, "Neutral"), (1, "Long")]:
        f1_scores   = [m["f1"].get(label, 0.0)        for m in all_metrics]
        prec_scores = [m["precision"].get(label, 0.0) for m in all_metrics]
        rec_scores  = [m["recall"].get(label, 0.0)    for m in all_metrics]
        print(
            f"  {name:<10} "
            f"{np.mean(f1_scores):>10.3f} "
            f"{np.std(f1_scores):>10.3f} "
            f"{np.mean(prec_scores):>12.3f} "
            f"{np.mean(rec_scores):>10.3f}"
        )

    # ── Per-fold F1 table for your results log ────────────────────────
    print("\n── Per-Fold F1 Scores ──────────────────────────────────────")
    print(f"  {'Fold':<6} {'Accuracy':>10} {'F1 Short':>10} {'F1 Neutral':>12} {'F1 Long':>10}")
    print(f"  {'─' * 52}")
    for i, m in enumerate(all_metrics):
        print(
            f"  {i+1:<6} "
            f"{m['accuracy']:>10.3f} "
            f"{m['f1'][-1]:>10.3f} "
            f"{m['f1'][0]:>12.3f} "
            f"{m['f1'][1]:>10.3f}"
        )
    print("\n── Feature Importance Analysis ─────────────────────────────")

    # Train a final model on the complete dataset for stable importance estimates
    # This is separate from the walk-forward models — used for analysis only
    X_full = master.drop(columns=["label", "ticker"])
    y_full = master["label"]

    final_model = train_model(X_full, y_full)
    importance_df = plot_feature_importance(
        model         = final_model,
        feature_names = X_full.columns.tolist(),
        output_path   = "charts/feature_importance.png",
    )
    
    
    

if __name__ == "__main__":
    main()