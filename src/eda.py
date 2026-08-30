"""
src/eda.py
----------
Exploratory analysis of the ML feature matrix and triple-barrier labels.

Produces four charts saved to charts/eda/ and prints a text summary:

  1. class_balance.png        — bar chart of +1 / 0 / -1 counts
  2. feature_distributions.png — per-feature histograms split by label class
  3. correlation_matrix.png   — Pearson correlation heatmap across all features
  4. labels_over_time.png     — label value plotted across the timeline

Entry point: run_eda(X, y)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── constants ─────────────────────────────────────────────────────────────────

CLASS_COLORS = {
    -1.0: "#e05c5c",   # red   — short
     0.0: "#a0a0a0",   # grey  — neutral
     1.0: "#5c9ee0",   # blue  — long
}
CLASS_LABELS = {-1.0: "Short (−1)", 0.0: "Neutral (0)", 1.0: "Long (+1)"}


# ── helpers ───────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path}")


# ── individual plots ──────────────────────────────────────────────────────────

def _plot_class_balance(y: pd.Series, out: str) -> None:
    counts = y.value_counts().sort_index()
    labels = [CLASS_LABELS[v] for v in counts.index]
    colors = [CLASS_COLORS[v] for v in counts.index]
    pcts   = 100 * counts / counts.sum()

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=0.8)

    for bar, pct in zip(bars, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{pct:.1f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_title("Class Balance", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Bar count")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, os.path.join(out, "class_balance.png"))


def _plot_feature_distributions(X: pd.DataFrame, y: pd.Series, out: str) -> None:
    """
    One histogram per feature, with three overlapping distributions —
    one per class. Shows whether a feature separates the classes.
    """
    features = X.columns.tolist()
    n_cols   = 3
    n_rows   = int(np.ceil(len(features) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3))
    axes_flat = axes.flatten()

    classes = sorted(y.dropna().unique())

    for i, feat in enumerate(features):
        ax = axes_flat[i]
        for cls in classes:
            vals = X.loc[y == cls, feat].dropna()
            ax.hist(
                vals,
                bins=30,
                alpha=0.5,
                color=CLASS_COLORS[cls],
                label=CLASS_LABELS[cls],
                density=True,
            )
        ax.set_title(feat, fontsize=9, fontweight="bold")
        ax.set_ylabel("Density", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)

    # Legend on the last used axis
    axes_flat[len(features) - 1].legend(fontsize=7, loc="upper right")

    # Hide any unused subplot slots
    for j in range(len(features), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Feature Distributions by Label Class", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, os.path.join(out, "feature_distributions.png"))


def _plot_correlation_matrix(X: pd.DataFrame, out: str) -> None:
    corr   = X.corr()
    n      = len(corr)
    labels = corr.columns.tolist()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    # Annotate each cell with its correlation value
    for row in range(n):
        for col in range(n):
            val       = corr.values[row, col]
            text_col  = "white" if abs(val) > 0.6 else "black"
            ax.text(col, row, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.5, color=text_col)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    _save(fig, os.path.join(out, "correlation_matrix.png"))


def _plot_labels_over_time(y: pd.Series, out: str) -> None:
    """
    Scatter plot of label value across the timeline.
    Shows whether the class distribution shifts over the data window —
    e.g. persistent long bias during a trending market.
    """
    y_valid = y.dropna()
    colors  = [CLASS_COLORS[v] for v in y_valid.values]

    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.scatter(
        y_valid.index, y_valid.values,
        c=colors, s=12, alpha=0.7, linewidths=0,
    )

    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Short (−1)", "Neutral (0)", "Long (+1)"], fontsize=9)
    ax.set_xlabel("Date")
    ax.set_title("Label Distribution Over Time", fontsize=13, fontweight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)

    # Add legend manually
    for cls, color in CLASS_COLORS.items():
        ax.scatter([], [], c=color, s=20, label=CLASS_LABELS[cls])
    ax.legend(loc="upper left", fontsize=8, framealpha=0.7)

    fig.tight_layout()
    _save(fig, os.path.join(out, "labels_over_time.png"))


# ── text summary ──────────────────────────────────────────────────────────────

def _print_text_summary(X: pd.DataFrame, y: pd.Series) -> None:
    print("\n── Feature–Label Correlations (Pearson r with y) ──────────────────")
    # y has values -1/0/1, so Pearson r gives a quick linear relevance signal
    corrs = X.corrwith(y).sort_values(key=abs, ascending=False)
    for feat, r in corrs.items():
        bar = "█" * int(abs(r) * 30)
        print(f"  {feat:<24} {r:+.4f}  {bar}")

    print("\n── Pairwise Feature Correlations > 0.7 (potential redundancy) ─────")
    corr     = X.corr().abs()
    upper    = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_cor = upper.stack()[upper.stack() > 0.7]
    if high_cor.empty:
        print("  None found — no obvious redundant feature pairs.")
    else:
        for (f1, f2), r in high_cor.items():
            print(f"  {f1}  ↔  {f2}  :  r = {r:.3f}")


# ── public API ────────────────────────────────────────────────────────────────

def run_eda(
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: str = "charts/eda",
) -> None:
    """
    Run the full exploratory analysis on the aligned feature matrix and labels.

    Parameters
    ----------
    X          : feature DataFrame (no NaNs — pass the post-dropna version)
    y          : label Series aligned to X
    output_dir : folder where PNGs are saved (created if it doesn't exist)
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[eda] Saving charts to {output_dir}/")

    _plot_class_balance(y, output_dir)
    _plot_feature_distributions(X, y, output_dir)
    _plot_correlation_matrix(X, output_dir)
    _plot_labels_over_time(y, output_dir)
    _print_text_summary(X, y)

    print(f"\n[eda] Done — 4 charts + text summary complete.")
