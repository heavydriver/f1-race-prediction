# Evaluation Metrics

How every model (baseline, Random Forest, XGBoost) is evaluated in this project.

Before computing any metric, continuous model outputs are converted into a valid finishing order `1..N` within each race (`to_race_ranks` in `notebooks/f1_utils.py`, ties broken by starting `grid`). All metrics are computed **per race** and then **averaged across races** in a split (train 2014–2023, validation 2024, test 2025). Final model scores are reported as **mean ± std** across the 5 random seeds (`[1, 7, 42, 99, 2026]`).

## Full-grid metrics (`notebooks/f1_utils.py`)

- **`mae` (Mean Absolute Error)** — *lower is better* (primary tuning metric)
  - Average number of places a driver's predicted finishing position is off from their actual finishing position: $\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |\hat{y}_i - y_i|$.
  - Example: an MAE of `3.28` means predictions are off by ~3.3 positions on average across the full grid.

- **`spearman` (Spearman rank correlation)** — *higher is better* (range `-1` to `+1`)
  - Measures how well the predicted finishing order matches the actual finishing order from P1 down to P20.
  - `+1.0` = exact order, `0.0` = no relationship, `-1.0` = reversed order.

- **`accuracy` (Exact position accuracy)** — *higher is better* (range `0` to `1`)
  - Fraction of drivers across the full grid whose predicted finishing position matches their **exact** actual finishing position (e.g. predicted P4 and finished P4).
  - Strict metric: predicting P4 when a driver finishes P5 counts as `0`, so values around `0.15–0.18` (3–4 exact spots out of 20) are normal.

## Top-10 (points) metrics (`notebooks/f1_utils.py`)

In F1, the **top 10** finishers score championship points. These metrics focus specifically on the actual top-10 finishers in each race:

- **`top10_recall`** — *higher is better* (range `0` to `1`)
  - Fraction of the 10 actual points finishers (P1–P10) who also appear in the predicted top 10, **ignoring exact order** inside the top 10.
  - Because both the predicted set and the actual set have 10 drivers, precision and recall are identical.
  - Example: `top10_recall = 0.76` means 7.6 out of 10 actual points finishers were predicted in the top 10.

- **`top10_accuracy`** — *higher is better* (range `0` to `1`)
  - Fraction of the 10 actual points finishers whose **exact** finishing position (P1, P2, …, P10) was predicted correctly.

- **`top10_spearman`** — *higher is better* (range `-1` to `+1`)
  - Spearman rank correlation between actual and predicted finishing positions restricted to the 10 actual points finishers. Measures how well the model orders the points scorers relative to each other.

## Top-3 (podium) metrics (`notebooks/f1_utils.py`)

These metrics focus specifically on the 3 actual podium finishers (P1–P3) in each race:

- **`podium_recall`** — *higher is better* (range `0` to `1`)
  - Fraction of the 3 actual podium finishers (P1–P3) who also appear in the predicted top 3, **ignoring exact order** on the podium.
  - Possible values per race: `0/3` (0%), `1/3` (33%), `2/3` (67%), or `3/3` (100%).

- **`podium_accuracy`** — *higher is better* (range `0` to `1`)
  - Fraction of the 3 actual podium finishers whose **exact** podium spot (P1, P2, or P3) was predicted correctly.

- **`podium_spearman`** — *higher is better* (range `-1` to `+1`)
  - Spearman rank correlation between actual and predicted finishing positions restricted to the 3 actual podium finishers. Measures whether the model ranks the three podium drivers in the right relative order (`+1.0` = all 3 in exact relative order, even if shifted; `-1.0` = reversed).

## Diagnostic metrics (tuning and error analysis)

- **`train_mae` and `mae_gap`** — `mae_gap = val_mae - train_mae`. Used during hyperparameter tuning to spot overfitting: a large positive `mae_gap` (very low train MAE, high val MAE) means the model memorized training races instead of generalizing.
- **`mae_gain`** — `mae_base - mae_model` per race. Positive means the model beat the grid baseline in that race; negative means the baseline was closer.
- **Top-10 confusion counts (`TP`, `FP`, `FN`, `TN`)** — breaks down Top-10 misses into **FP (wrongly included)**: predicted in top 10 but finished P11+ (often DNFs or midfield drops), and **FN (wrongly left out)**: predicted P11+ but finished in the points.

## Quick reference

| Metric | Scope | Range | Better | Plain-English meaning |
|---|---|---|---|---|
| `mae` | Full grid | `0+` | Lower | Average position error across all drivers |
| `spearman` | Full grid | `-1` to `1` | Higher | Overall finishing order agreement (P1 to P20) |
| `accuracy` | Full grid | `0` to `1` | Higher | Share of all drivers predicted in their exact spot |
| `top10_recall` | Top 10 | `0` to `1` | Higher | Share of the 10 points finishers predicted in top 10 (any order) |
| `top10_accuracy` | Top 10 | `0` to `1` | Higher | Share of the 10 points finishers predicted in their exact spot |
| `top10_spearman` | Top 10 | `-1` to `1` | Higher | Relative order agreement among the actual top-10 finishers |
| `podium_recall` | Top 3 | `0` to `1` | Higher | Share of the 3 podium finishers predicted in top 3 (any order) |
| `podium_accuracy` | Top 3 | `0` to `1` | Higher | Share of the 3 podium finishers predicted in their exact spot |
| `podium_spearman` | Top 3 | `-1` to `1` | Higher | Relative order agreement among the actual podium finishers |
| `mae_gap` | Tuning | any | Closer to `0` | `val_mae - train_mae`; checks overfitting during tuning |
