import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# ── Hyperparameters ────────────────────────────────────────────────────────────
LGBM_PARAMS = {
    "objective":         "multiclass",
    "num_class":         3,           # -1, 0, +1 (remapped to 0, 1, 2 internally)
    "metric":            "multi_logloss",
    "n_estimators":      200,         # upper bound — early stopping will cut this
    "learning_rate":     0.05,
    "max_depth":         4,
    "num_leaves":        15,          # 2^max_depth = 16; keep just below to limit complexity
    "min_child_samples": 20,          # no leaf from fewer than 20 samples
    "reg_alpha":         0.1,         # L1
    "reg_lambda":        1.0,         # L2
    "class_weight":      "balanced",  # upweights neutral class automatically
    "subsample":         0.8,         # row sampling per tree — mild regularization
    "colsample_bytree":  0.8,         # feature sampling per tree
    "random_state":      42,
    "verbosity":         -1,          # suppress LightGBM's own output
}

# LightGBM needs integer class labels starting at 0
# Your labels are -1, 0, +1 — remap them
LABEL_MAP     = {-1: 0, 0: 1, 1: 2}
LABEL_MAP_INV = {0: -1, 1: 0, 2: 1}
CLASS_NAMES   = {-1: "Short", 0: "Neutral", 1: "Long"}


# ── Label helpers ──────────────────────────────────────────────────────────────
def encode_labels(y: pd.Series) -> np.ndarray:
    """Map {-1, 0, +1} → {0, 1, 2} for LightGBM."""
    return y.map(LABEL_MAP).to_numpy(dtype=int)


def decode_labels(y_encoded: np.ndarray) -> np.ndarray:
    """Map {0, 1, 2} → {-1, 0, +1} for human-readable output."""
    return np.vectorize(LABEL_MAP_INV.get)(y_encoded)


# ── Training ───────────────────────────────────────────────────────────────────
def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> lgb.LGBMClassifier:
    """
    Train a LightGBM multiclass classifier on the full training set.
    """
    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    y_train_enc = encode_labels(y_train)
    model.fit(X_train, y_train_enc)
    return model


# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate_model(
    model:  lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fold:   int = None,
) -> Dict[str, Any]:
    """
    Evaluate model on a test set. Prints a readable summary and returns a
    metrics dict for aggregation across walk-forward folds.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1 (each a dict keyed by
    original label: -1, 0, +1), confusion_matrix (np.ndarray)
    """
    y_enc  = encode_labels(y_test)
    y_pred_enc = model.predict(X_test)
    y_pred = decode_labels(y_pred_enc)
    y_true = y_test.to_numpy()

    acc = accuracy_score(y_enc, y_pred_enc)

    # per-class metrics; labels order: 0→Short(-1), 1→Neutral(0), 2→Long(+1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_enc, y_pred_enc, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_enc, y_pred_enc, labels=[0, 1, 2])

    # Build metrics dict keyed by original label values
    orig_labels = [-1, 0, 1]
    metrics = {
        "accuracy":  acc,
        "precision": dict(zip(orig_labels, precision)),
        "recall":    dict(zip(orig_labels, recall)),
        "f1":        dict(zip(orig_labels, f1)),
        "support":   dict(zip(orig_labels, support)),
        "confusion_matrix": cm,
    }

    # ── Readable terminal summary ──────────────────────────────────────────────
    fold_label = f"Fold {fold}" if fold is not None else "Evaluation"
    print(f"\n── {fold_label} Results {'─' * (40 - len(fold_label))}")
    print(f"  Accuracy: {acc:.3f}")
    print(f"\n  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>8} {'Support':>9}")
    print(f"  {'─'*50}")
    for orig, name in CLASS_NAMES.items():
        print(
            f"  {name:<10} "
            f"{metrics['precision'][orig]:>10.3f} "
            f"{metrics['recall'][orig]:>10.3f} "
            f"{metrics['f1'][orig]:>8.3f} "
            f"{metrics['support'][orig]:>9}"
        )
    print(f"\n  Confusion matrix (rows=actual, cols=predicted):")
    print(f"  {'':8} {'Short':>8} {'Neutral':>8} {'Long':>8}")
    for i, name in enumerate(["Short", "Neutral", "Long"]):
        print(f"  {name:<8} {cm[i, 0]:>8} {cm[i, 1]:>8} {cm[i, 2]:>8}")

    return metrics


# ── Serialization ──────────────────────────────────────────────────────────────
def save_model(model: lgb.LGBMClassifier, path: str) -> None:
    """Serialize model to disk with joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"  Model saved → {path}")


def load_model(path: str) -> lgb.LGBMClassifier:
    """Load a serialized model from disk."""
    model = joblib.load(path)
    print(f"  Model loaded ← {path}")
    return model

def plot_feature_importance(
    model:         lgb.LGBMClassifier,
    feature_names: list[str],
    output_path:   str = "charts/feature_importance.png",
) -> pd.DataFrame:
    """
    Extract and plot feature importances from a trained LightGBM model.

    LightGBM reports two importance types:
      - 'split' : how many times a feature was used to split a node
      - 'gain'  : total reduction in loss from splits on this feature

    Gain is more meaningful for identifying truly useful features —
    a feature used many times for tiny improvements ranks lower on gain
    than one used fewer times for large improvements.

    Returns a DataFrame of importances sorted by gain descending.
    """
    importances_split = model.feature_importances_  # default is split count
    
    # Get gain importances via the booster directly
    booster = model.booster_
    importances_gain = booster.feature_importance(importance_type="gain")

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "split":   importances_split,
        "gain":    importances_gain,
    }).sort_values("gain", ascending=False).reset_index(drop=True)

    # ── Print table to terminal ────────────────────────────────────────────────
    print("\n── Feature Importances (sorted by gain) ────────────────────")
    print(f"  {'Rank':<6} {'Feature':<25} {'Gain':>10} {'Split':>8}")
    print(f"  {'─' * 52}")
    for i, row in importance_df.iterrows():
        bar = "█" * int(40 * row["gain"] / importance_df["gain"].max())
        print(f"  {i+1:<6} {row['feature']:<25} {row['gain']:>10.1f} {row['split']:>8}  {bar}")

    # Flag near-zero features
    zero_threshold = importance_df["gain"].max() * 0.02  # less than 2% of top feature
    weak_features  = importance_df[importance_df["gain"] < zero_threshold]["feature"].tolist()
    if weak_features:
        print(f"\n  ⚠  Near-zero importance (< 2% of max gain): {weak_features}")
        print(f"     Consider dropping these before Phase 4 retraining.")

    # ── Plot ───────────────────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Feature Importance — LightGBM (trained on full dataset)", fontsize=13)

    for ax, metric in zip(axes, ["gain", "split"]):
        sorted_df = importance_df.sort_values(metric, ascending=True)
        ax.barh(sorted_df["feature"], sorted_df[metric], color="#4C72B0")
        ax.set_title(f"Importance by {metric.capitalize()}")
        ax.set_xlabel(metric.capitalize())
        ax.axvline(
            x=importance_df[metric].max() * 0.02,
            color="red", linestyle="--", linewidth=0.8,
            label="2% threshold"
        )
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved → {output_path}")

    return importance_df