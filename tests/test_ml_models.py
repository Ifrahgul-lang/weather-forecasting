"""Unit tests for src/forecasting/ml_models.py."""

import numpy as np
import pandas as pd
import pytest

from src import feature_engineering as fe
from src.forecasting import ml_models as mlm


def _make_multi_location_panel(n_days=300):
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)

    dfs = []
    for name, lat, offset in [("CityA", 10.0, 0), ("CityB", -30.0, 15)]:
        temp = 20 + offset + 5 * np.sin(2 * np.pi * t / 365) + np.random.default_rng(0).normal(0, 0.5, n_days)
        dfs.append(pd.DataFrame({
            "country": [name] * n_days,
            "location_name": [name] * n_days,
            "last_updated_local_dt": dates,
            "temperature_celsius": temp,
            "latitude": [lat] * n_days,
            "longitude": [0.0] * n_days,
        }))
    raw = pd.concat(dfs, ignore_index=True)
    panel = fe.build_daily_panel(raw, value_cols=["temperature_celsius", "latitude", "longitude"])
    panel = fe.add_lag_and_rolling_features(
        panel, target_col="temperature_celsius", lags=[1, 7], rolling_windows=[7]
    )
    return panel


def test_get_feature_columns_finds_lag_and_rolling_and_calendar_features():
    panel = _make_multi_location_panel()
    features = mlm.get_feature_columns(
        panel, target_col="temperature_celsius", exclude=["latitude", "longitude"]
    )

    assert "temperature_celsius_lag1" in features
    assert "temperature_celsius_lag7" in features
    assert "temperature_celsius_rollmean7" in features
    assert "day_of_year" in features
    assert "temperature_celsius" not in features  # raw target must never be a feature
    assert "latitude" not in features  # explicitly excluded


def test_per_location_model_trains_and_predicts_reasonably():
    panel = _make_multi_location_panel()
    city_a = panel[panel["location_name"] == "CityA"]
    train, val, test = fe.chronological_split(city_a, test_days=30, val_days=30)

    features = mlm.get_feature_columns(panel, "temperature_celsius", exclude=["latitude", "longitude"])
    model, train_time = mlm.train_xgboost_per_location(train, features, "temperature_celsius")
    preds, predict_time = mlm.predict_xgboost(model, test, features)

    assert train_time > 0
    assert preds.notna().any()
    # predictions should be in a physically sane ballpark for this synthetic series (15-30C range)
    assert preds.dropna().between(10, 35).all()


def test_pooled_model_trains_across_multiple_locations():
    panel = _make_multi_location_panel()
    train, val, test = fe.chronological_split(panel, test_days=30, val_days=30)

    features = mlm.get_feature_columns(panel, "temperature_celsius", exclude=["latitude", "longitude"])
    model, train_time, all_features, location_categories = mlm.train_xgboost_pooled(
        train, features, "temperature_celsius"
    )

    assert "_location_key" in all_features
    assert train_time > 0

    preds, _ = mlm.predict_xgboost(model, test, all_features, location_categories=location_categories)
    assert preds.notna().any()


def test_predict_xgboost_requires_categories_for_pooled_model():
    """Calling predict without location_categories on a pooled model must
    raise, not silently produce category-blind (wrong) predictions -- this
    is exactly the failure mode a mismatched-categorical-codes bug would
    otherwise hide.
    """
    panel = _make_multi_location_panel()
    train, val, test = fe.chronological_split(panel, test_days=30, val_days=30)
    features = mlm.get_feature_columns(panel, "temperature_celsius", exclude=["latitude", "longitude"])
    model, _, all_features, _ = mlm.train_xgboost_pooled(train, features, "temperature_celsius")

    with pytest.raises(ValueError, match="location_categories"):
        mlm.predict_xgboost(model, test, all_features)  # missing location_categories


def test_location_key_categorical_codes_are_consistent_between_train_and_predict():
    """Directly test the property that actually matters: the same location
    string must map to the same categorical code whether it appears in a
    large training frame or a tiny single-row prediction frame. This is
    the exact bug class the location_categories parameter exists to
    prevent (see _build_location_key's docstring).
    """
    train_df = pd.DataFrame({
        "country": ["CityA"] * 5 + ["CityB"] * 5,
        "location_name": ["CityA"] * 5 + ["CityB"] * 5,
    })
    train_key = mlm._build_location_key(train_df, "country", "location_name")
    categories = train_key.cat.categories

    # a tiny predict-time frame containing ONLY CityB
    predict_df = pd.DataFrame({"country": ["CityB"], "location_name": ["CityB"]})
    predict_key_naive = mlm._build_location_key(predict_df, "country", "location_name")
    predict_key_fixed = mlm._build_location_key(predict_df, "country", "location_name", categories)

    # Without a fixed category list, CityB gets code 0 in this tiny frame
    # (it's the only category present) -- but CityB's code in the training
    # frame is 1 (CityA=0, CityB=1 alphabetically). This is the bug.
    assert predict_key_naive.cat.codes.iloc[0] != train_key[train_key == "CityB||CityB"].cat.codes.iloc[0]

    # With the fixed category list passed through, codes match correctly.
    assert predict_key_fixed.cat.codes.iloc[0] == train_key[train_key == "CityB||CityB"].cat.codes.iloc[0]


def test_location_feature_is_learned_when_it_is_the_only_predictive_signal():
    """Rather than asserting an emergent tree-splitting decision on data
    where lag features dominate (which they legitimately do -- see the
    feature-importance check this test replaced), construct a minimal case
    where location IS the only signal available, and confirm the pooled
    model actually learns to use it.
    """
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({
        "country": ["CityA"] * n + ["CityB"] * n,
        "location_name": ["CityA"] * n + ["CityB"] * n,
        "month": rng.integers(1, 13, size=2 * n),
        # target depends ONLY on location, nothing else
        "temperature_celsius": [10.0] * n + [30.0] * n,
    })
    df["_location_key"] = mlm._build_location_key(df, "country", "location_name")
    categories = df["_location_key"].cat.categories

    from xgboost import XGBRegressor
    model = XGBRegressor(n_estimators=50, max_depth=3, enable_categorical=True, random_state=42)
    model.fit(df[["month", "_location_key"]], df["temperature_celsius"])

    test_a = pd.DataFrame({"country": ["CityA"], "location_name": ["CityA"], "month": [6]})
    test_b = pd.DataFrame({"country": ["CityB"], "location_name": ["CityB"], "month": [6]})
    test_a["_location_key"] = mlm._build_location_key(test_a, "country", "location_name", categories)
    test_b["_location_key"] = mlm._build_location_key(test_b, "country", "location_name", categories)

    pred_a = model.predict(test_a[["month", "_location_key"]])[0]
    pred_b = model.predict(test_b[["month", "_location_key"]])[0]

    assert pred_a < 20 < pred_b  # model correctly learned the location-driven split
