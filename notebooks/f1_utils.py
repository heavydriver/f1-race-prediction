"""Shared helpers for the F1 race prediction notebooks.

All notebooks import from here so they use the same seeds, splits, metrics,
and plot theme.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SEEDS = [1, 7, 42, 99, 2026]

TRAIN_YEARS = list(range(2014, 2024))  # 2014-2023
VAL_YEAR = 2024
TEST_YEAR = 2025

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "driver_race_features.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"

TARGET = "finish_position"
PIT_LANE = 99

ALL_METRICS = [
    "mae", "spearman", "accuracy",
    "top10_recall", "top10_accuracy", "top10_spearman",
    "podium_recall", "podium_accuracy", "podium_spearman",
]

# ----------------------------------------------------------------------------
# Plot theme (light background, Formula 1 reds)
# ----------------------------------------------------------------------------
F1_RED = "#E10600"
F1_CARBON = "#15151E"
F1_PALETTE = [F1_RED, "#FF5A4F", "#B30500", "#FF9A94", "#6E0300", F1_CARBON]
SPLIT_COLORS = {"train": "#FF9A94", "val": "#FF5A4F", "test": F1_RED}
F1_CMAP = "Reds"


def set_f1_theme():
    """Apply the shared light F1-red plot theme."""
    sns.set_theme(style="whitegrid", palette=F1_PALETTE)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FFF8F7",
        "axes.edgecolor": "#E5C9C7",
        "grid.color": "#F2DCDA",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelcolor": F1_CARBON,
        "text.color": F1_CARBON,
        "xtick.color": F1_CARBON,
        "ytick.color": F1_CARBON,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save_fig(fig, notebook_name, file_name):
    """Save a figure to figures/<notebook_name>/<file_name>.png."""
    out_dir = FIGURES_DIR / notebook_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{file_name}.png")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    """Load the driver-race feature table."""
    return pd.read_csv(path)


def split_by_year(df):
    """Chronological split: train 2014-2023, val 2024, test 2025."""
    train = df[df["year"].isin(TRAIN_YEARS)].reset_index(drop=True)
    val = df[df["year"] == VAL_YEAR].reset_index(drop=True)
    test = df[df["year"] == TEST_YEAR].reset_index(drop=True)
    return train, val, test


# ----------------------------------------------------------------------------
# Ranking
# ----------------------------------------------------------------------------
def to_race_ranks(df, score_col, tiebreak_col="grid"):
    """Turn a score (lower = better) into a finishing order 1..N per race.

    Works for the grid baseline and for model regression outputs alike.
    Ties are broken by `tiebreak_col` (missing values go last).
    """
    order = df.sort_values(
        ["raceId", score_col, tiebreak_col], na_position="last", kind="mergesort"
    )
    ranks = order.groupby("raceId").cumcount() + 1
    return ranks.reindex(df.index).astype(int)


def rank_predictions(split_df, raw_pred):
    """Attach continuous predictions and rank them 1..N within each race."""
    out = split_df.copy()
    out["pred_score"] = raw_pred
    out["pred_position"] = to_race_ranks(out, "pred_score")
    return out


def predict_baseline(data, pit_lane=PIT_LANE):
    """Grid-order baseline: finish where you start, pit-lane starts placed last."""
    out = data.copy()
    out["start_pos"] = out["grid"].where(out["grid"] != 0, pit_lane)
    out["pred_position"] = to_race_ranks(out, "start_pos")
    return out


# ----------------------------------------------------------------------------
# Metrics (computed per race, then averaged over races)
# ----------------------------------------------------------------------------
def _race_scores(actual, pred):
    actual = np.asarray(actual)
    pred = np.asarray(pred)
    pred_podium = set(np.where(pred <= 3)[0])
    true_podium = set(np.where(actual <= 3)[0])
    return {
        "accuracy": np.mean(actual == pred),
        "mae": np.mean(np.abs(actual - pred)),
        "podium_recall": len(pred_podium & true_podium) / 3,
        "spearman": spearmanr(actual, pred).statistic,
    }


def per_race_metrics(df, pred_col, target_col=TARGET):
    """One row of metrics per race (useful for plots)."""
    rows = []
    for race_id, race in df.groupby("raceId"):
        scores = _race_scores(race[target_col], race[pred_col])
        scores.update({
            "raceId": race_id,
            "year": race["year"].iloc[0],
            "round": race["round"].iloc[0],
            "race_name": race["race_name"].iloc[0],
        })
        rows.append(scores)
    cols = ["raceId", "year", "round", "race_name",
            "accuracy", "mae", "podium_recall", "spearman"]
    return pd.DataFrame(rows)[cols].sort_values(["year", "round"]).reset_index(drop=True)


def evaluate(df, pred_col, target_col=TARGET):
    """Average of the per-race metrics -> dict."""
    races = per_race_metrics(df, pred_col, target_col)
    return races[["accuracy", "mae", "podium_recall", "spearman"]].mean().to_dict()


def per_race_subset_metrics(df_pred, pred_col, k, prefix, target_col=TARGET):
    """Per-race recall, exact accuracy, and Spearman over the actual top-k finishers."""
    rows = []
    for race_id, race in df_pred.groupby("raceId"):
        actual = race[target_col].to_numpy()
        pred = race[pred_col].to_numpy()
        actual_top = actual <= k
        pred_top = pred <= k
        rows.append({
            "raceId": race_id,
            "year": race["year"].iloc[0],
            "round": race["round"].iloc[0],
            "race_name": race["race_name"].iloc[0],
            f"{prefix}_recall": float(np.sum(actual_top & pred_top) / k),
            f"{prefix}_accuracy": float(np.mean(pred[actual_top] == actual[actual_top])),
            f"{prefix}_spearman": float(spearmanr(actual[actual_top], pred[actual_top]).statistic),
        })
    return pd.DataFrame(rows).sort_values(["year", "round"]).reset_index(drop=True)


def subset_metrics(df_pred, pred_col, k, prefix, target_col=TARGET):
    """Average of per-race top-k recall, accuracy, and Spearman -> dict."""
    races = per_race_subset_metrics(df_pred, pred_col, k, prefix, target_col)
    cols = [f"{prefix}_recall", f"{prefix}_accuracy", f"{prefix}_spearman"]
    return races[cols].mean().to_dict()


def evaluate_all(df_pred, pred_col, target_col=TARGET):
    """Full-grid, Top-10, and Top-3 (podium) metrics averaged across races -> dict."""
    base = evaluate(df_pred, pred_col, target_col)
    t10 = subset_metrics(df_pred, pred_col, 10, "top10", target_col)
    pod = subset_metrics(df_pred, pred_col, 3, "podium", target_col)
    assert np.isclose(base["podium_recall"], pod["podium_recall"])
    return {
        "mae": base["mae"],
        "spearman": base["spearman"],
        "accuracy": base["accuracy"],
        **t10,
        **pod,
    }


def per_race_all_metrics(df_pred, pred_col, target_col=TARGET):
    """One row of all 9 metrics (full-grid, Top-10, podium) per race."""
    base = per_race_metrics(df_pred, pred_col, target_col)
    t10 = per_race_subset_metrics(df_pred, pred_col, 10, "top10", target_col)
    pod = per_race_subset_metrics(df_pred, pred_col, 3, "podium", target_col)
    merged = (
        base.drop(columns=["podium_recall"])
        .merge(t10[["raceId", "top10_recall", "top10_accuracy", "top10_spearman"]], on="raceId")
        .merge(pod[["raceId", "podium_recall", "podium_accuracy", "podium_spearman"]], on="raceId")
    )
    cols = ["raceId", "year", "round", "race_name", *ALL_METRICS]
    return merged[cols].sort_values(["year", "round"]).reset_index(drop=True)


def summarize_seeds(results_list):
    """Mean and std of each metric across seed runs (list of dicts)."""
    results = pd.DataFrame(results_list)
    return results.agg(["mean", "std"]).T
