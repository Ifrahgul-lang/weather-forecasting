# Performance & Efficiency Review

All numbers below are measured, not estimated, on the actual 158,845-row
`GlobalWeatherRepository.csv` in this sandbox (single-core, no GPU). Re-run
any of these yourself with `time python main.py` or the timing cells in the
relevant notebook.

## Data loading and storage

| Format | Disk size | Load time | Memory (loaded) |
|---|---|---|---|
| Raw CSV (41 columns) | 41.9 MB | 2.91s | 68.8 MB |
| Processed Parquet (38 columns) | 4.9 MB | 1.91s | 44.4 MB |

**Design decisions applied:**
- `data_loader.py` uses `usecols=` to load only the columns the pipeline
  actually needs (30 of 41 raw columns), not the full file.
- String columns (`country`, `location_name`) are loaded as pandas
  `string` dtype; low-cardinality text columns (`timezone`,
  `condition_text`, `wind_direction`, `moon_phase`) as `category` --
  cutting memory for those columns substantially versus generic `object`.
- Parquet output is ~88% smaller on disk than the source CSV (columnar
  compression) and is what every downstream notebook reads, so the full
  158K-row cleaning pipeline only needs to run once per raw-data update,
  not once per notebook.

## End-to-end cleaning pipeline (`main.py`)

**4.09 seconds** wall-clock for the complete Phase 3 pipeline: load →
duplicate/glitch-row removal → sentinel replacement → non-negativity
enforcement → physical-bounds validation → datetime parsing → temporal
feature derivation → parquet write, on all 158,845 rows.

## Feature engineering (`src/feature_engineering.py`)

| Stage | Time | Scope |
|---|---|---|
| `build_daily_panel` | 0.50s | 149,675 rows -> 150,576 daily-grid rows, 184 locations |
| `add_lag_and_rolling_features` | 1.05s | 5 lags + 3 rolling windows x 4 stats, all 184 locations |

Both are vectorized pandas group-transform operations -- no Python-level
per-row loops -- which is why 150K+ rows across 184 independent location
groups complete in about 1.5 seconds combined.

## Model training and inference

| Model | Scope | Train time | Predict time |
|---|---|---|---|
| Naive / Seasonal Naive | 1 location | <0.01s | <0.01s |
| Holt-Winters | 1 location (~700 train days) | ~0.05-0.1s | included in fit |
| XGBoost, per-location | 1 location (~580 usable train rows) | ~0.1-0.3s | <0.01s |
| XGBoost, per-location (all 184, Phase 7) | 184 locations | 52.3s total (~0.28s/location) | included |
| **XGBoost, pooled** | **184 locations, ~128,566 train rows** | **3.16s** | **0.07s (10,979 test rows)** |

**The headline efficiency finding is also the headline accuracy finding**
(Phase 6/7): the pooled model is not just more accurate than 184 separate
per-location models, it is **~16x faster to train** (3.16s vs 52.3s) because
XGBoost's tree-building amortizes across all locations in one pass instead
of paying per-model fitting overhead 184 times. Better accuracy and better
compute efficiency pointed the same direction here -- not a trade-off we
had to make a call on.

## Feature importance (`src/feature_importance.py`)

| Method | Time | Scope |
|---|---|---|
| XGBoost native (gain) | 0.002s | Reads already-fitted model, no extra computation |
| Permutation importance | 6.56s | 10,859 validation rows, 18 features, 10 repeats |
| SHAP (TreeExplainer) | 1.29s | 2,000-row subsample (capped for speed, see module docstring) |

## Ensemble weight optimization (`src/forecasting/ensemble.py`)

Weight optimization via `scipy.optimize.minimize` (SLSQP) on the full
11,031-row validation set: well under 1 second for a 2-model blend.

## Memory-conscious decisions summary

1. Selective column loading at the CSV read step (not "load everything,
   drop later").
2. `category`/`string` dtypes instead of generic `object` for text columns.
3. Parquet as the canonical processed-data format -- smaller on disk,
   avoids re-parsing 41 raw CSV columns in every notebook.
4. SHAP capped to a 2,000-row subsample for aggregate importance ranking
   (per-row SHAP cost scales with rows x features x trees; 2,000 rows is
   enough for a stable global ranking, confirmed by the strong rank
   correlation with the two other importance methods in Phase 8).
5. Vectorized pandas operations throughout `feature_engineering.py` and
   `validation.py` -- no `.apply()` with a Python callable on the full
   158K-row frame anywhere in the row-level pipeline.

## What we did NOT need to optimize

Given the dataset's actual size (158,845 rows, ~5MB compressed), none of
the pipeline stages approached a runtime or memory ceiling worth
engineering around further (no stage exceeds ~55 seconds; the full
notebook suite runs end-to-end in a few minutes). Parallelization,
chunked/streaming processing, and GPU acceleration were considered and
explicitly not used -- they would add complexity without a measurable
benefit at this data scale. This is a `pandas`/`XGBoost`-appropriate
problem size, not a big-data problem, and the pipeline is built
accordingly rather than over-engineered for a scale this dataset isn't at.
