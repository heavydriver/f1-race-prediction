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


# ----------------------------------------------------------------------------
# Feature engineering (restored + leak-free target encodings + race-relative)
# ----------------------------------------------------------------------------
RESTORED_RAW_COLS = [
    "round", "quali_position", "last_quali_session", "quali_gap_to_pole_s",
    "teammate_quali_gap_s", "grid_minus_quali",
    "driver_champ_pos", "driver_champ_points",
    "constructor_champ_pos", "constructor_champ_points", "constructor_avg_finish_l3",
    "races_with_constructor", "stint_races_with_constructor",
    "career_races", "career_podiums", "career_avg_finish", "career_dnf_rate",
    "circuit_races", "circuit_avg_finish", "circuit_podiums", "circuit_dnf_rate",
    "avg_finish_l3", "season_dnf_rate", "driver_age_years",
    "circuit_position_gain_avg", "circuit_safety_car_rate", "rain",
]
CIRCUIT_TYPES = ["Permanent", "Street", "Hybrid"]


def compute_rolling_te(df_all, train_years, group_col, target_col, m=10.0):
    """Leak-free smoothed target encoding: (sum + m * prior) / (count + m).

    - Rows inside `train_years`: stats over strictly earlier training races only.
    - Rows outside `train_years`: final stats from `train_years`; unseen groups get `prior`.
    """
    train_mask = df_all["year"].isin(train_years)
    prior = float(df_all.loc[train_mask, target_col].mean())

    tr = df_all.loc[train_mask, [group_col, "year", "round", target_col]]
    race_agg = (
        tr.groupby([group_col, "year", "round"])[target_col]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values([group_col, "year", "round"])
    )
    race_agg["cum_sum"] = race_agg.groupby(group_col)["sum"].cumsum() - race_agg["sum"]
    race_agg["cum_cnt"] = race_agg.groupby(group_col)["count"].cumsum() - race_agg["count"]
    race_agg["te"] = (race_agg["cum_sum"] + m * prior) / (race_agg["cum_cnt"] + m)

    final_agg = tr.groupby(group_col)[target_col].agg(["sum", "count"])
    final_te = (final_agg["sum"] + m * prior) / (final_agg["count"] + m)

    merged = df_all[[group_col, "year", "round"]].merge(
        race_agg[[group_col, "year", "round", "te"]],
        on=[group_col, "year", "round"],
        how="left",
    )
    te_vals = merged["te"].to_numpy(dtype=float, copy=True)
    outside = ~train_mask.to_numpy()
    te_vals[outside] = df_all.loc[outside, group_col].map(final_te).fillna(prior).to_numpy(dtype=float)
    return pd.Series(te_vals, index=df_all.index)


def build_engineered_features(df_all, train_years):
    """Restored + race-relative feature table with zero label leakage.

    Returns (feat, restored_cols, rel_cols): `restored_cols` is the 37-feature set,
    `rel_cols` adds 13 within-race relative features (50 total).
    Target encodings are fit on `train_years` only.
    """
    feat = pd.DataFrame(index=df_all.index)

    race_size = df_all.groupby("raceId")["grid"].transform("count").astype(float)
    grid_clean = df_all["grid"].where(df_all["grid"] != 0, race_size + 1.0).astype(float)

    feat["grid_clean"] = grid_clean
    feat["is_pit_lane"] = (df_all["grid"] == 0).astype(float)
    for c in RESTORED_RAW_COLS:
        feat[c] = df_all[c].astype(float)
    for ct in CIRCUIT_TYPES:
        feat[f"circuit_type_{ct}"] = (df_all["circuit_type"] == ct).astype(float)

    for name, group, target, m in [
        ("driver_te_pos", "driverId", TARGET, 10.0),
        ("constructor_te_pos", "constructorId", TARGET, 10.0),
        ("circuit_te_pos", "circuitId", TARGET, 20.0),
        ("driver_te_dnf", "driverId", "dnf", 15.0),
        ("constructor_te_dnf", "constructorId", "dnf", 15.0),
    ]:
        feat[name] = compute_rolling_te(df_all, train_years, group, target, m=m)

    restored_cols = list(feat.columns)

    # Within-race relative features (pre-race data only, grouped by raceId)
    tmp = pd.DataFrame({
        "raceId": df_all["raceId"],
        "constructorId": df_all["constructorId"],
        "grid_clean": grid_clean,
        "quali_gap": df_all["quali_gap_to_pole_s"].astype(float),
        "avg_l3": df_all["avg_finish_l3"].astype(float),
        "career_avg": df_all["career_avg_finish"].astype(float),
        "cons_l3": df_all["constructor_avg_finish_l3"].astype(float),
        "champ_pos": df_all["driver_champ_pos"].replace(0, np.nan).astype(float),
        "cons_champ_pos": df_all["constructor_champ_pos"].replace(0, np.nan).astype(float),
    }, index=df_all.index)
    by_race = tmp.groupby("raceId")
    by_team = tmp.groupby(["raceId", "constructorId"])

    feat["race_size"] = race_size
    feat["grid_pct"] = (grid_clean - 1.0) / (race_size - 1.0).clip(lower=1.0)
    feat["quali_gap_vs_median"] = tmp["quali_gap"] - by_race["quali_gap"].transform("median")
    feat["quali_gap_rank_pct"] = by_race["quali_gap"].rank(method="average", na_option="bottom", pct=True)

    # Team pace: best quali gap in the team (fallback: team's best grid slot)
    team_best_gap = by_team["quali_gap"].transform("min")
    team_best_grid = by_team["grid_clean"].transform("min")
    feat["constructor_best_quali_gap"] = team_best_gap
    tmp["team_pace_key"] = team_best_gap.fillna(100.0 + team_best_grid)
    team_tbl = tmp[["raceId", "constructorId", "team_pace_key"]].drop_duplicates(["raceId", "constructorId"])
    team_tbl = team_tbl.assign(
        constructor_pace_rank=team_tbl.groupby("raceId")["team_pace_key"].rank(method="average")
    )
    feat["constructor_pace_rank"] = (
        tmp[["raceId", "constructorId"]]
        .merge(team_tbl[["raceId", "constructorId", "constructor_pace_rank"]],
               on=["raceId", "constructorId"], how="left")["constructor_pace_rank"]
        .to_numpy(dtype=float)
    )

    # Negative = started ahead of teammate
    team_grid_sum = by_team["grid_clean"].transform("sum")
    team_cnt = by_team["grid_clean"].transform("count")
    teammate_grid = np.where(team_cnt > 1, (team_grid_sum - grid_clean) / (team_cnt - 1), grid_clean)
    feat["teammate_grid_diff"] = grid_clean - teammate_grid

    tmp["form_proxy"] = tmp["avg_l3"].fillna(tmp["career_avg"]).fillna(grid_clean)
    by_race = tmp.groupby("raceId")
    feat["form_rank_in_race"] = by_race["form_proxy"].rank(method="average", pct=True)
    for name, col in [
        ("constructor_form_rank_in_race", "cons_l3"),
        ("driver_champ_rank_in_race", "champ_pos"),
        ("cons_champ_rank_in_race", "cons_champ_pos"),
    ]:
        feat[name] = by_race[col].rank(method="average", na_option="bottom", pct=True)

    # Out-of-position indicators
    feat["grid_vs_form"] = grid_clean - tmp["avg_l3"]
    feat["grid_vs_constructor_pace"] = grid_clean - (2.0 * feat["constructor_pace_rank"] - 0.5)

    rel_cols = list(feat.columns)
    return feat, restored_cols, rel_cols


def feature_matrices(df_all, train_years, eval_year, cols=None):
    """Engineered features fit on `train_years` -> (X_tr, tr_sub, X_ev, ev_sub).

    `cols` defaults to the full 50-feature race-relative set.
    """
    feat, _, rel_cols = build_engineered_features(df_all, train_years)
    cols = cols or rel_cols
    tr_mask = df_all["year"].isin(train_years)
    ev_mask = df_all["year"] == eval_year
    return (
        feat.loc[tr_mask, cols].reset_index(drop=True),
        df_all.loc[tr_mask].reset_index(drop=True),
        feat.loc[ev_mask, cols].reset_index(drop=True),
        df_all.loc[ev_mask].reset_index(drop=True),
    )


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
METRIC_GRID = [
    ("Overall", [("mae", "MAE"), ("spearman", "Spearman"), ("accuracy", "Exact acc")]),
    ("Top 10", [("top10_recall", "Top-10 recall"), ("top10_spearman", "Top-10 Spearman"),
                ("top10_accuracy", "Top-10 exact acc")]),
    ("Top 3", [("podium_recall", "Podium recall"), ("podium_spearman", "Podium Spearman"),
               ("podium_accuracy", "Podium exact acc")]),
]


def plot_metric_bars(results, title):
    """3x3 grid of the 9 metrics (rows: overall, top 10, top 3), one bar per model.

    `results` is {model_name: (means_dict, stds_dict)}; stds may be None.
    """
    names = list(results)
    colors = ["#FF9A94", F1_RED, "#B30500", F1_CARBON, "#FF5A4F", "#6E0300"]

    xs = [0.6 * i for i in range(len(names))]

    fig, axes = plt.subplots(3, 3, figsize=(10, 8.5))
    for row, (row_name, metrics) in enumerate(METRIC_GRID):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            vals = [results[n][0][metric] for n in names]
            errs = [(results[n][1] or {}).get(metric, 0.0) for n in names]
            bars = ax.bar(xs, vals, width=0.3, color=colors[: len(names)], edgecolor=F1_CARBON,
                          linewidth=0.5)
            # MAE is in grid positions, not a [0, 1] score
            top = max(v + e for v, e in zip(vals, errs)) if metric == "mae" else 1.0
            for x, v, e in zip(xs, vals, errs):
                if e > 0:
                    ax.errorbar(x, v, yerr=e, color=F1_CARBON, capsize=4)
                ax.text(x, v + e + 0.02 * top, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=9, fontweight="bold")
            ax.set_ylim(0, top * 1.15)
            if metric != "mae":
                ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_xlim(xs[0] - 0.4, xs[-1] + 0.4)
            ax.set_xticks([])
            ax.set_title(label)
            if col == 0:
                ax.set_ylabel(row_name, fontsize=12, fontweight="bold")
    fig.legend(bars, names, loc="lower center", ncol=len(names), frameon=False, fontsize=11)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
