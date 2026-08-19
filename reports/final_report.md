# Weather Trend Forecasting — Final Report

**Dataset:** Kaggle Global Weather Repository (`GlobalWeatherRepository.csv`)
**Prepared for:** Advanced Data Science Assessment — AI Engineer + Data Scientist Internship
**In partnership with:** [The Product Manager Accelerator (PMA)](https://www.pmaccelerator.io)

---

## 1. Problem Statement

Build a production-quality, end-to-end data science project on global weather
data: clean it defensibly, understand it honestly, detect genuine anomalies,
forecast temperature with a scientifically valid methodology, and report
findings a technical reviewer can trust — including where the data *can't*
support a conclusion, which is treated as a first-class finding, not a gap
to paper over.

## 2. Dataset Overview

- **158,845 raw rows**, 41 source columns, 2024-05-16 to 2026-08-12 (~2.24 years)
- 286 unique (country, location_name) pairs; ~1 observation/location/day, irregular timing
- `last_updated` is **local time**; `last_updated_epoch` is **UTC** — a distinction that
  matters for every chronological operation in this project
- After cleaning: **158,823 rows**, **264 unique locations**, of which **184 have
  ≥700 daily records** and form the "forecast-ready" universe used from Phase 3 onward

## 3. Data Quality

A hand-audited, evidence-based inventory (not assumed):

| Issue | Scale | Evidence |
|---|---|---|
| One-time scraper glitch: mistranslated country names paired with wrong `location_name` | 22 rows, exactly 2 dates (2024-06-25, 2024-07-13) | Verified by exact string match, not a threshold guess |
| Persistent mislabeling: `Indonesia`/`Laos` (814 records, full history) | 1 location | Flagged, not silently fixed — insufficient info to safely reassign |
| `-9999` sentinel values in air-quality columns | 2 cells | Classic missing-value placeholder |
| Negative PM10 readings | 2 cells | Physically impossible |
| Impossible temperature (79.3°C), wind (2963 kph), pressure (3000-3006mb) | 4 cells | Exceed real-world physical records |
| Genuine high-altitude low pressure (Addis Ababa, Nairobi, etc.) | 10 cells preserved | Station-level, non-sea-level-reduced pressure — not an error |
| Visibility values clustering on round numbers | ~3,558 rows | Source reports whole-mile increments — a resolution artifact, not noise |

## 4. Data Cleaning

`src/config.py` + `config/*.yaml`/`.json` separate **reusable rules** from
**this dataset's specific findings** — the pipeline runs unchanged against a
different weather CSV by swapping config files, not editing code. Cleaning
is a `WeatherDataCleaner` class: duplicate removal → documented-glitch-row
removal → cell-level physical-bounds validation (with an altitude-aware
pressure exception, config-driven, not hardcoded) → datetime/temporal
feature derivation. A real logic bug in the altitude exception (it rescued
impossible *high* pressure readings, not just legitimate *low* ones) was
caught during EDA review and fixed with a regression test.

## 5. Exploratory Data Analysis

(`notebooks/02_eda.ipynb`) Confirmed hemisphere-correct seasonality
(Ottawa/Oslo swing ~25-30°C annually, Jakarta/Nairobi stay flat), a
physically expected correlation structure (temp vs. humidity -0.34, temp vs.
UV +0.48), and a genuine non-monotonic precipitation-by-latitude pattern
(equatorial zone wettest, subtropical zone driest — Hadley cell circulation,
not a simple latitude gradient). A precipitation-by-zone boxplot initially
rendered unreadable (zero-inflated data) and was fixed with a log1p
transform rather than shown broken.

## 6. Anomaly Detection

(`notebooks/03_anomaly_detection.ipynb`) Two methods compared, not blended:
**per-location IQR** (temperature: ~1.2% flagged) and **Isolation Forest on
location-relative z-scores** (multivariate: 2.00% flagged, matching the
configured contamination). They agree only modestly (Jaccard ≈ 0.11) because
they answer different questions. IQR was also tested on precipitation and
found to fail outright on zero-inflated data (82/184 locations get a
degenerate zero-width bound) — documented as a technique limitation, not
worked around silently. Multivariate anomalies concentrate in tropical/
coastal climates and are 3x enriched for rain-related conditions —
corroborating evidence they're genuine weather events.

## 7. Forecasting Methodology

(`notebooks/04_forecasting.ipynb`) Daily-resolution panel per location
(`src/feature_engineering.py`), explicit NaN for genuine calendar gaps
(never silently skipped), leakage-safe lag/rolling features (`shift(1)`
before any window, verified by exact-value unit tests), and a single global
chronological date cutoff shared across all locations for train/val/test —
never random, never location-inconsistent. Naive, Seasonal Naive,
Holt-Winters, per-location XGBoost, and pooled XGBoost were compared.
Holt-Winters' seasonal component correctly never activated (only ~1.9 of
the required 2 annual cycles available) — the code detects this and falls
back to trend-only automatically rather than forcing an unreliable fit.

## 8. Model Comparison

| Model | Representative-city MAE range (°C) | Notes |
|---|---|---|
| Naive (persistence) | 1.4 – 9.9 | Baseline |
| Seasonal Naive | varies | Requires ≥365 days train history |
| Holt-Winters | 6.6 – 12.7 | Seasonal component unusable everywhere (fallback triggered) |
| XGBoost (per-location) | 1.8 – 7.1 | **Loses to naive** in 2/7 lowest-variance equatorial cities (overfitting on ~580 rows) |
| **XGBoost (pooled, 184 locations)** | **0.8 – 2.4** | **Wins on all 7/7 representative cities** |

**Winning model: pooled XGBoost.** Trained once (~128,000 rows, ~3.2s),
generalizes better than per-location models by sharing structure across
climates while still calibrating a location-specific baseline via a
categorical location feature.

## 9. Ensemble Results

(`notebooks/05_ensemble.ipynb`) Validation-optimized weighted averaging
(convex combination, weights fit via constrained optimization on the
**full** ~11,000-row validation set) converged to **100.00% weight on
pooled XGBoost, 0.00% on per-location XGBoost** — the ensemble provides
**no improvement**. A smaller, noisier per-city (~60-row) version of this
same analysis initially looked more promising for 1-2 cities but failed to
generalize to test data, illustrating exactly why the brief requires
validation-based weight fitting at proper scale. **Per the brief's explicit
instruction, we do not force an ensemble into the final solution** — the
pooled XGBoost from Phase 6 remains the recommended model, unchanged.

## 10. Climate Analysis

(`notebooks/06_climate_and_air_quality.ipynb`) A naive year-over-year
temperature trend looked dramatic (Cairo -5.2°C/yr) but was investigated,
not reported: local sampling hour drifted systematically from ~13:00 (2024)
to ~8:45 (2026) globally — independently re-verified in this review
(13.12h → 8.81h) — which alone fabricates an apparent cooling trend since
afternoons are warmer than mornings. **No trend is reported.** What the
data *can* support safely: seasonal characterization (within-year, no
cross-year confound) and cross-sectional country comparisons — both used
instead.

## 11. Environmental / Air Quality Analysis

All six pollutants correlate weakly with weather variables (|r| < 0.26,
Ozone strongest) — weather alone is a poor predictor of pollution here,
consistent with pollution being driven by local emission sources the
weather variables don't capture. Correlation only; causation never claimed.

## 12. Feature Importance

(`notebooks/07_feature_importance_and_spatial.ipynb`) Three independent
methods (XGBoost native, permutation, SHAP) agree strongly (pairwise
Spearman rank correlation 0.68–0.82): `temperature_celsius_lag1`
(yesterday's value) dominates, `rollmean7` second. Location and calendar
features rank lower — explicitly **not** because they don't matter (Phase 4
proved they do), but because lag features already encode most of that
information implicitly. High importance means model reliance, not causation.

## 13. Spatial Analysis

Two views: the latitude-band proxy (temperature drops monotonically;
precipitation doesn't, following circulation patterns instead) and an
empirical K-Means clustering on each location's own climate statistics,
which recovers interpretable groups (continental-cold, desert-arid,
tropical-rainforest, plus two intermediate groups) without an imposed
threshold — and catches distinctions the latitude proxy can't, like 8
near-equatorial Sahel-belt cities (Ouagadougou, N'Djamena, Bamako, Niamey,
and others) clustering with the desert group rather than tropical
rainforest, verified against the actual location list rather than assumed.

## 14. Key Findings

1. Pooled XGBoost is the best forecasting model, decisively — 0.8-2.4°C MAE
   vs. 1.4-9.9°C for naive persistence, and it beats per-location models
   even on their own home turf.
2. Ensembling does not help once tested at proper statistical scale — an
   honest negative result, not a forced improvement.
3. A systematic sampling-time drift, not real climate change, explains an
   apparent multi-degree-per-year cooling trend — caught by investigating a
   suspicious result instead of reporting it.
4. IQR breaks down on zero-inflated variables (precipitation); per-location
   statistics (not global) are essential throughout, from anomaly detection
   to feature importance.
5. Weather variables are weak predictors of air quality in this dataset.

## 15. Limitations

- **2.24 years of history** is insufficient for climate-trend claims of any
  kind, confound or not — every "trend" statement in this project is scoped
  to "observed pattern in this dataset."
- Holt-Winters' seasonal component was never usable (< 2 full annual cycles).
- One location (`Indonesia`/`Laos`) has unresolved, persistent geocoding
  mislabeling that could not be safely auto-corrected.
- The sandboxed environment has no internet access to basemap tile
  servers, so spatial visualizations use coordinate scatter plots rather
  than a geographic basemap.
- Forecasting is daily-resolution only; the source data has no reliable
  intraday granularity to support hourly forecasting.

## 16. Future Work

- Acquire a longer-history version of this dataset (or a second data source)
  to properly test seasonal models and any climate-trend hypothesis.
- Investigate and potentially correct the upstream sampling-time drift at
  the source, or model it explicitly as a covariate rather than excluding
  trend analysis entirely.
- Extend pooled XGBoost with true SHAP interaction values to explore
  cross-feature effects beyond the current global importance ranking.
- Add a proper geographic basemap (e.g. via a local shapefile) if the
  deployment environment has one available.

## 17. Conclusion

This project demonstrates a complete, defensible data science workflow: every
cleaning decision is documented and testable, every anomaly is explained
rather than assumed, every model is compared against a real baseline, the
ensemble question is answered with evidence rather than an assumption, and
— critically — a plausible-looking but confounded climate trend was caught
and correctly withheld rather than reported. 87 automated tests (98% line
coverage of `src/`), 7 executed notebooks with zero errors, and independent
verification of every headline number back this report.

---

## About The Product Manager Accelerator

This project was completed as part of an assessment for **[The Product
Manager Accelerator (PMA)](https://www.pmaccelerator.io)**, a product
management training organization founded by Dr. Nancy Li. Based on PMA's
published site content, the organization offers certified product
management courses (interview preparation, resume review, salary
negotiation, and AI product management tracks) aimed at helping aspiring
and current product managers break into and advance within top technology
companies. PMA separately operates **PMA Kids**, a nonprofit whose stated
mission is to break down financial barriers and achieve educational
fairness by providing free product-management education to teenagers from
underserved communities, with a long-term goal of establishing schools
worldwide to broaden access to the field.

*This summary is based on publicly available information from
pmaccelerator.io as of August 2026; refer to their website for current
program details.*
