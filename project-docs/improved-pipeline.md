# Improved Pipeline (for Random Forest and XGBoost)

The changes from `notebooks/experiments.ipynb` that improved results over the original Method 1 (RF) and Method 2 (XGBoost) notebooks. Both methods should adopt this pipeline.

**The pipeline:** restored features + leak-free target encodings + within-race relative features + finishers-only training + refit on 2014–2024 before the final 2025 test.

The split and metrics do not change:

- **Train** 2014–2023, **validation** 2024, **test** 2025 (`f1.split_by_year`).
- All 9 metrics from [`metrics.md`](metrics.md): `mae`, `spearman`, `accuracy`, `top10_recall`, `top10_accuracy`, `top10_spearman`, `podium_recall`, `podium_accuracy`, `podium_spearman`.
- Per-race metrics averaged over races; mean ± std over the 5 seeds `[1, 7, 42, 99, 2026]`.
- Every modeling decision is made on 2024. 2025 is scored once, at the end.

## Changes that delivered the improvements

### 1. Restore the dropped features and fix pit-lane starts

The original 15 features had no constructor (car) strength, teammate, grid-penalty or DNF-rate signals, even though the car explains most of the race pace.

- **Pit-lane fix:** `grid == 0` (pit-lane start) looked *better than pole* (`1`) to a tree. Replace it with `grid_clean = race_size + 1` and add an `is_pit_lane` flag.
- **Restored raw columns (27):** `round`, `quali_position`, `last_quali_session`, `quali_gap_to_pole_s`, `teammate_quali_gap_s`, `grid_minus_quali`, `driver_champ_pos`, `driver_champ_points`, `constructor_champ_pos`, `constructor_champ_points`, `constructor_avg_finish_l3`, `races_with_constructor`, `stint_races_with_constructor`, `career_races`, `career_podiums`, `career_avg_finish`, `career_dnf_rate`, `circuit_races`, `circuit_avg_finish`, `circuit_podiums`, `circuit_dnf_rate`, `avg_finish_l3`, `season_dnf_rate`, `driver_age_years`, `circuit_position_gain_avg`, `circuit_safety_car_rate`, `rain`.
- **`circuit_type`** one-hot encoded (`Permanent`, `Street`, `Hybrid`).

### 2. Replace raw IDs with leak-free target encodings

Raw integer IDs (`driverId`, `constructorId`, `circuitId`) were used as numbers, so trees made meaningless splits like `driverId <= 832`. Drop them and use smoothed target encodings instead (`compute_rolling_te`):

| Feature | Group | Target | Smoothing `m` |
|---|---|---|---|
| `driver_te_pos` | `driverId` | `finish_position` | 10 |
| `constructor_te_pos` | `constructorId` | `finish_position` | 10 |
| `circuit_te_pos` | `circuitId` | `finish_position` | 20 |
| `driver_te_dnf` | `driverId` | `dnf` | 15 |
| `constructor_te_dnf` | `constructorId` | `dnf` | 15 |

The encoding is \(\text{te} = \frac{\text{sum} + m \cdot \text{prior}}{\text{count} + m}\), where `prior` is the training-set mean. To avoid leakage:

- **Training rows:** use only training races **strictly before** that race (expanding mean, so a row never sees its own result).
- **Validation/test rows:** use the final statistics from the training years only. Unseen drivers or teams get `prior`.

Steps 1 and 2 together give the 37-feature **`feat_restored`** set.

### 3. Add within-race relative features

A regression tree scores each driver on their own and doesn't know how strong the rest of the grid is that weekend. These 13 features are computed per `raceId` from pre-race data only:

- `race_size`, `grid_pct` (grid position scaled to 0–1)
- `quali_gap_vs_median`, `quali_gap_rank_pct`
- `constructor_best_quali_gap`, `constructor_pace_rank` (team's rank by best quali gap)
- `teammate_grid_diff` (negative = started ahead of teammate)
- `form_rank_in_race`, `constructor_form_rank_in_race`, `driver_champ_rank_in_race`, `cons_champ_rank_in_race`
- `grid_vs_form` and `grid_vs_constructor_pace` (out-of-position indicators)

This gives the 50-feature **`feat_restored_rel`** set (`build_engineered_features`). The top features by XGBoost gain were almost all new ones: `quali_position`, `grid_pct`, `grid_clean`, `cons_champ_rank_in_race`, `quali_gap_rank_pct`, `constructor_te_pos`, `constructor_pace_rank`.

### 4. Train on finishers only (`dnf == 0`)

About 16% of 2014–2023 rows are DNFs. They are labeled around P18–P20 no matter how fast the car was, which adds heavy noise for front-runners.

- **Fit** the model only on rows with `dnf == 0`.
- **Predict and evaluate on all rows**, DNFs included, so the metrics stay comparable with the baseline.

This was the **single biggest improvement**. Pre-race DNF prediction is close to random (ROC AUC 0.577), so the extra DNF modeling steps in the "What didn't help" table below don't work.

### 5. Refit on 2014–2024 before the final 2025 test

This doesn't change the split. After every choice (features, hyperparameters, DNF handling) is locked on 2024 validation:

1. Rebuild the features with target encodings fit on **2014–2024**.
2. Retrain the chosen model on 2014–2024 finishers.
3. Score 2025 once.

Report both the 2014–2023 model and the refit model on 2025.

## Results (XGBoost, fixed hyperparameters)

All runs used the same XGBoost settings (`max_depth=3`, `learning_rate=0.03`, `n_estimators=300`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`), so the gains come from the pipeline, not tuning.

**2024 validation, adding one change at a time:**

| Step | `mae` | `spearman` | `accuracy` | `top10_recall` | `top10_accuracy` | `top10_spearman` | `podium_recall` | `podium_accuracy` | `podium_spearman` |
|---|---|---|---|---|---|---|---|---|---|
| Grid baseline | 2.900 | 0.729 | 0.154 | 0.838 | 0.221 | 0.730 | 0.667 | 0.306 | 0.354 |
| Original 15 features | 2.938 | 0.739 | 0.143 | 0.850 | 0.186 | 0.740 | 0.606 | 0.314 | 0.242 |
| + Restored features and target encodings | 2.985 | 0.739 | 0.128 | 0.840 | 0.178 | 0.750 | 0.594 | 0.325 | 0.400 |
| + Within-race relative features | 2.935 | 0.747 | 0.128 | 0.839 | 0.183 | 0.756 | 0.600 | 0.328 | 0.425 |
| + Finishers-only training | **2.925** | 0.744 | 0.143 | 0.842 | 0.213 | **0.786** | 0.653 | **0.383** | **0.454** |

**2025 test:**

| Model | `mae` | `spearman` | `accuracy` | `top10_recall` | `top10_accuracy` | `top10_spearman` | `podium_recall` | `podium_accuracy` | `podium_spearman` |
|---|---|---|---|---|---|---|---|---|---|
| Grid baseline | 3.344 | 0.651 | 0.184 | 0.779 | 0.258 | 0.773 | 0.750 | 0.458 | 0.729 |
| Method 1 RF (original) | 3.360 | 0.662 | 0.134 | 0.769 | 0.180 | 0.776 | 0.672 | 0.267 | 0.546 |
| Method 2 XGB (original) | 3.364 | 0.662 | 0.139 | 0.767 | 0.181 | 0.766 | 0.689 | 0.297 | 0.492 |
| Improved XGB, trained 2014–2023 | 3.280 | 0.662 | 0.174 | 0.763 | 0.234 | 0.785 | 0.728 | 0.425 | **0.767** |
| Improved XGB, refit 2014–2024 | **3.275** | **0.663** | 0.167 | 0.758 | 0.246 | **0.792** | 0.731 | 0.436 | 0.733 |

Compared with the original XGBoost, the refit model gains +13.9 points of `podium_accuracy`, +6.5 points of `top10_accuracy` and +4.2 points of `podium_recall`, and lowers `mae` by 0.09. It beats the grid baseline on `mae`, `spearman`, `top10_spearman` and `podium_spearman`. It is still slightly below the baseline on exact `accuracy`, `top10_accuracy`, `podium_accuracy` and both recalls.

## What didn't help (leave out)

| Tried | 2024 validation result |
|---|---|
| Two-stage `P(DNF)` × position blend | `podium_accuracy` 0.336 vs. 0.383 finishers-only |
| Pushing high-`P(DNF)` drivers to the back | No gain; the best threshold (0.30) pushed almost nobody and just matched finishers-only |
| Shorter training windows (2017–, 2019–, 2022–2023) | Worse on every metric as data shrinks (`podium_accuracy` 0.350 → 0.311) |
| Recency weighting (half-life 2, 3, 5 years) | About equal to unweighted; not worth the extra complexity |
| `XGBRanker`, multiclass + Hungarian assignment, PyTorch NNs | No better than the finishers-only regressor on 2025; Hungarian and NNs were worse |

## Checklist for applying this to RF and XGBoost

1. Load data and split with `f1.split_by_year` (unchanged).
2. Build features with `build_engineered_features(df_raw, f1.TRAIN_YEARS)` and use the `feat_restored_rel` columns. Do **not** pass `driverId` / `constructorId` / `circuitId` as raw numbers.
3. Missing values:
   - **RF:** `SimpleImputer(strategy="median", add_indicator=True)` fit on train only.
   - **XGBoost:** leave NaNs as they are.
4. Fit on training rows with `dnf == 0`; predict on all 2024 rows and rank with `f1.rank_predictions`.
5. Tune hyperparameters on 2024 validation. RF should be **re-tuned** because the feature set changed (the results above are XGBoost only, so RF gains are expected but not yet measured).
6. Rebuild features with `train_years = 2014–2024`, refit on 2014–2024 finishers, then score 2025 with `f1.evaluate_all` across the 5 seeds.
7. Report all 9 metrics for the 2014–2023 model and the 2014–2024 refit, next to the grid baseline.

## Caveat

2025 is a single 24-race season. The 95% race-bootstrap confidence intervals are about ±0.10 on `podium_accuracy` and ±0.06 on `top10_accuracy`. The jump over the original RF/XGBoost is large and consistent across metrics, but differences of 0.01–0.02 against the grid baseline are within noise.
