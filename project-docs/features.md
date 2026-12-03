# Features

One row per driver per race (2014–2025). All stats below use only data from **before** that race, except identifiers and the race’s own grid/qualifying.

See `data/driver_race_features.csv`.

## Identifiers

- `row_id` — `{raceId}_{driverId}`
- `raceId`, `year`, `round`, `date`, `race_name`
- `driverId`, `driver_ref`
- `constructorId`, `constructor_ref`
- `circuitId`, `circuit_ref`

## Grid and qualifying

- `grid` — starting grid position (pit lane / missing grid filled from quali when needed)
- `quali_position` — official qualifying result
- `last_quali_session` — last session the driver set a time in: `1` (Q1), `2` (Q2), or `3` (Q3)
- `quali_gap_to_pole_s` — last quali session time (Q3, else Q2, else Q1) minus the fastest time in that same session (seconds, never negative)
- `teammate_quali_gap_s` — this driver’s last-session time minus teammate’s (seconds; negative = faster). Empty if either driver has no quali time.
- `grid_minus_quali` — grid minus quali position (penalties / pit lane)

## Championship and team form

- `driver_champ_pos`, `driver_champ_points`, `driver_champ_wins` — standings after the previous race this season (0 at round 1)
- `constructor_champ_pos`, `constructor_champ_points`, `constructor_champ_wins` — same for the team
- `constructor_avg_finish_l3` — team mean finish over the last 3 races this season
- `races_with_constructor` — career races with this constructor before this race
- `stint_races_with_constructor` — consecutive races in the current stint with this team

## Driver history

- `career_races`, `career_wins`, `career_podiums`, `career_avg_finish`, `career_dnf_rate` — career totals / mean finish / DNF share before this race
- `circuit_races`, `circuit_avg_finish`, `circuit_wins`, `circuit_podiums` — this driver at this circuit before this race
- `avg_finish_l3` — mean finish over the last 3 races this season
- `season_dnf_rate` — DNF share this season before this race (`positionText` is letters)
- `circuit_dnf_rate` — DNF share at this circuit before this race
- `driver_age_years` — age on race day

## Circuit and race setting

- `circuit_type` — Permanent / Street / Hybrid
- `circuit_alt` — altitude (metres)
- `circuit_position_gain_avg` — historical mean of `(grid - finish)` at this circuit (higher = more place-changing)
- `circuit_safety_car_rate` — share of earlier races here with at least one safety car
- `circuit_safety_car_avg` — mean safety-car count per earlier race here
- `circuit_red_flag_rate` — share of earlier races here with at least one red flag
- `race_time_of_day` — `day` / `twilight` / `night` from local start hour

## Weather

Open-Meteo historical hourly values at the circuit (`lat`/`lng`) for the UTC hour of race start. Same values for every driver in a race.

- `air_temp` — 2 m air temperature (°C)
- `wind_speed` — 10 m wind speed (km/h)
- `humidity` — 2 m relative humidity (%)
- `rain` — `1` if that hour had rain (`rain` mm > 0), else `0`. Lights-out wet/dry, not rainfall over the whole race.

## Targets

- `finish_position` — classified finishing position (prediction target)
- `dnf` — `1` if the driver did not finish, else `0`

## Missing values

Empty is not the same as `0`.

- **`0` on purpose:** championship pos/points/wins at round 1 (and debutants with no prior standing). Counts like `career_races`, `circuit_wins` are also `0` when there is no history. `rain` is `0` when the start hour was dry.
- **Empty on purpose:** means and rates with no sample yet (`avg_finish_l3`, `season_dnf_rate`, `constructor_avg_finish_l3` at round 1; `circuit_avg_finish` / `circuit_dnf_rate` on a first visit; quali columns if there is no time). Do not fill those with `0` — that looks like a win or a perfect quali.
- **Career fallbacks:** `career_avg_finish` and `career_dnf_rate` are filled whenever the driver has raced before, including at round 1. True rookies stay empty.

## Model features (50)

The models do not use the CSV columns directly. `build_engineered_features` in `notebooks/f1_utils.py` turns them into 50 numeric features: 37 base features plus 13 within-race relative features.

### Transformations

1. **Pit-lane grid fix** — `grid = 0` (pit-lane start) becomes `race_size + 1` in `grid_clean`; `is_pit_lane` flags it.
2. **Pass-through** — 27 raw columns cast to float, no scaling.
3. **One-hot** — `circuit_type` → `circuit_type_Permanent`, `circuit_type_Street`, `circuit_type_Hybrid`.
4. **Leak-free smoothed target encoding** — `(sum + m * prior) / (count + m)`, prior = training-set mean of the target. Training rows use only strictly earlier training races (expanding window). Val/test rows use the final training-period value; unseen groups get the prior.
5. **Within-race relative features** — computed per `raceId` (percentile ranks, gaps to the race median, teammate and team-pace comparisons).

**Not used:** identifiers (`driverId` / `constructorId` / `circuitId` only through target encodings), `year`, `date`, raw `grid`, `driver_champ_wins`, `constructor_champ_wins`, `career_wins`, `circuit_wins`, `circuit_alt`, `circuit_safety_car_avg`, `circuit_red_flag_rate`, `race_time_of_day`, `air_temp`, `wind_speed`, `humidity`.

### Grid (2)

1. `grid_clean` — grid position, pit lane = `race_size + 1`
2. `is_pit_lane` — `1` for a pit-lane start

### Raw pass-through (27)

3–29. `round`, `quali_position`, `last_quali_session`, `quali_gap_to_pole_s`, `teammate_quali_gap_s`, `grid_minus_quali`, `driver_champ_pos`, `driver_champ_points`, `constructor_champ_pos`, `constructor_champ_points`, `constructor_avg_finish_l3`, `races_with_constructor`, `stint_races_with_constructor`, `career_races`, `career_podiums`, `career_avg_finish`, `career_dnf_rate`, `circuit_races`, `circuit_avg_finish`, `circuit_podiums`, `circuit_dnf_rate`, `avg_finish_l3`, `season_dnf_rate`, `driver_age_years`, `circuit_position_gain_avg`, `circuit_safety_car_rate`, `rain` (definitions above)

### Circuit type (3)

30. `circuit_type_Permanent`
31. `circuit_type_Street`
32. `circuit_type_Hybrid`

### Target encodings (5)

33. `driver_te_pos` — `driverId` → `finish_position`, m = 10
34. `constructor_te_pos` — `constructorId` → `finish_position`, m = 10
35. `circuit_te_pos` — `circuitId` → `finish_position`, m = 20
36. `driver_te_dnf` — `driverId` → `dnf`, m = 15
37. `constructor_te_dnf` — `constructorId` → `dnf`, m = 15

### Within-race relative (13)

38. `race_size` — number of starters in the race
39. `grid_pct` — `(grid_clean - 1) / (race_size - 1)`; 0 = pole, 1 = last, > 1 = pit lane
40. `quali_gap_vs_median` — `quali_gap_to_pole_s` minus the race median
41. `quali_gap_rank_pct` — percentile rank of the quali gap in the race (no time = last)
42. `constructor_best_quali_gap` — smaller quali gap of the team's cars
43. `constructor_pace_rank` — team rank in the race by best quali gap (1 = fastest); teams with no time go behind, ordered by best grid slot
44. `teammate_grid_diff` — `grid_clean` minus teammate's (negative = ahead; 0 with no teammate)
45. `form_rank_in_race` — percentile rank of `avg_finish_l3`, falling back to `career_avg_finish`, then `grid_clean`
46. `constructor_form_rank_in_race` — percentile rank of `constructor_avg_finish_l3` (missing = last)
47. `driver_champ_rank_in_race` — percentile rank of `driver_champ_pos` (0 = missing = last)
48. `cons_champ_rank_in_race` — percentile rank of `constructor_champ_pos` (0 = missing = last)
49. `grid_vs_form` — `grid_clean - avg_finish_l3` (positive = starting behind recent form)
50. `grid_vs_constructor_pace` — `grid_clean - (2 * constructor_pace_rank - 0.5)`, grid slot vs. the mean slot the team's pace implies (positive = out of position)

## Training setup

1. Split by year: train 2014–2023, val 2024, test 2025. Final models refit on 2014–2024 (target encodings included) and score 2025.
2. Train on finishers only (`dnf == 0`); target is `finish_position`. Predictions are ranked 1..N within each race (ties broken by grid).
3. Random Forest: `SimpleImputer(strategy="median", add_indicator=True)` fit on training rows only. 16 of the 50 features can be missing, so the forest sees 66 inputs (50 + 16 missing flags).
4. XGBoost: keeps NaNs and learns a default branch. No imputation or scaling.
