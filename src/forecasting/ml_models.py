"""ML forecasting: gradient-boosted trees on leakage-safe lag/rolling/
calendar features (see src/feature_engineering.py).

Two modes, both using the exact same feature pipeline:

- **Per-location**: one model per city, trained only on that city's history.
  Simple, interpretable, but each model sees only ~500-600 training days.
- **Pooled**: one model trained across ALL forecast-ready locations at once,
  with location identity as a categorical feature. Far more training rows;
  tests whether cross-location learning (e.g. "what humidity+pressure
  patterns precede a temperature swing" learned from one climate transfers
  to another) beats the simpler per-location approach.

Both are compared honestly in the notebook -- this module makes no claim
about which wins ahead of time.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

DEFAULT_XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)


def get_feature_columns(df: pd.DataFrame, target_col: str, exclude: list[str]) -> list[str]:
    """Every lag/rolling/calendar feature column, excluding raw target,
    identifiers, and anything explicitly excluded (e.g. other raw weather
    columns that weren't turned into leakage-safe lag features).
    """
    candidates = [
        c for c in df.columns
        if (c.endswith(tuple(f"_lag{i}" for i in range(1, 366)))
            or "_rollmean" in c or "_rollstd" in c
            or c in ("day_of_year", "month", "doy_sin", "doy_cos"))
        and c != target_col
        and c not in exclude
    ]
    return candidates


def train_xgboost_per_location(
    train: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    xgb_params: dict | None = None,
) -> tuple[XGBRegressor, float]:
    """Train one XGBoost model on a single location's training rows.
    Rows with any NaN feature or NaN target are dropped (early-history rows
    where lag/rolling windows aren't full yet).
    """
    params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {})}
    clean = train.dropna(subset=feature_columns + [target_col])

    model = XGBRegressor(**params)
    t0 = time.time()
    model.fit(clean[feature_columns], clean[target_col])
    train_time = time.time() - t0

    logger.info(
        "Per-location XGBoost trained on %s rows (%s dropped for NaN) in %.2fs",
        len(clean), len(train) - len(clean), train_time,
    )
    return model, train_time


def _build_location_key(
    df: pd.DataFrame,
    country_col: str,
    location_col: str,
    categories: pd.Index | list[str] | None = None,
) -> pd.Series:
    """Build the `_location_key` categorical column with an EXPLICIT,
    fixed category list when one is supplied.

    This matters: if train and predict each independently call
    `.astype("category")` on their own (different) subset of rows, pandas
    infers a different category-to-integer-code mapping each time -- a
    predict-time frame containing only "CityB" would get code 0 for
    "CityB", even though "CityB" was code 1 during training. XGBoost's
    categorical split logic depends on these codes lining up, so this
    mismatch silently produces wrong (or in the worst case, category-
    blind) predictions rather than raising an error. Always pass the
    training-time categories through to prediction-time calls.
    """
    key = df[country_col].astype(str) + "||" + df[location_col].astype(str)
    if categories is not None:
        return key.astype(pd.CategoricalDtype(categories=categories))
    return key.astype("category")


def train_xgboost_pooled(
    train: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    location_col: str = "location_name",
    country_col: str = "country",
    xgb_params: dict | None = None,
) -> tuple[XGBRegressor, float, list[str], pd.Index]:
    """Train one XGBoost model pooled across every location in `train`.

    Location identity is encoded as a categorical feature (XGBoost's native
    categorical support), letting the model learn location-specific
    baselines while sharing tree structure across locations. Returns the
    fitted model, training time, the final feature list (including the
    encoded location feature), and the exact category list used -- this
    category list MUST be passed to predict_xgboost for every subsequent
    prediction call, or category codes will not line up (see
    _build_location_key).
    """
    params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {})}
    work = train.copy()
    work["_location_key"] = _build_location_key(work, country_col, location_col)
    location_categories = work["_location_key"].cat.categories

    all_features = feature_columns + ["_location_key", "latitude", "longitude"]
    clean = work.dropna(subset=feature_columns + [target_col])

    model = XGBRegressor(**params, enable_categorical=True)
    t0 = time.time()
    model.fit(clean[all_features], clean[target_col])
    train_time = time.time() - t0

    logger.info(
        "Pooled XGBoost trained on %s rows across %s locations (%s dropped for NaN) in %.2fs",
        len(clean), clean["_location_key"].nunique(), len(work) - len(clean), train_time,
    )
    return model, train_time, all_features, location_categories


def predict_xgboost(
    model: XGBRegressor,
    df: pd.DataFrame,
    feature_columns: list[str],
    location_col: str = "location_name",
    country_col: str = "country",
    location_categories: pd.Index | list[str] | None = None,
) -> tuple[pd.Series, float]:
    """Predict with either a per-location or pooled model.

    If the model was trained with a `_location_key` feature (pooled mode),
    `location_categories` (returned by train_xgboost_pooled) MUST be passed
    so the categorical codes match what the model was trained on -- see
    _build_location_key for why this isn't optional in practice.
    """
    work = df.copy()
    if "_location_key" in feature_columns:
        if location_categories is None:
            raise ValueError(
                "Pooled model requires location_categories from "
                "train_xgboost_pooled() to be passed here -- otherwise "
                "categorical codes at predict time will not match training "
                "and predictions will silently ignore location identity."
            )
        work["_location_key"] = _build_location_key(work, country_col, location_col, location_categories)

    valid = work[feature_columns].notna().all(axis=1)
    predictions = pd.Series(np.nan, index=df.index)

    t0 = time.time()
    if valid.any():
        predictions.loc[valid] = model.predict(work.loc[valid, feature_columns])
    predict_time = time.time() - t0

    return predictions, predict_time
