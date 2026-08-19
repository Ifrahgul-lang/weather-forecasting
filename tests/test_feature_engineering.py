"""Unit tests for src/feature_engineering.py.

Leakage tests assert EXACT values, not just "is not null" -- a lag/rolling
feature that's merely non-null but computed from the wrong window would
pass a weaker check and still be wrong.
"""

import numpy as np
import pandas as pd
import pytest

from src import feature_engineering as fe


def _make_single_location_df(n=20, gap_at=None):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "country": ["X"] * n,
        "location_name": ["Y"] * n,
        "last_updated_local_dt": dates,
        "temperature_celsius": np.arange(n, dtype=float),
    })
    if gap_at is not None:
        df = df.drop(index=gap_at).reset_index(drop=True)
    return df


def test_build_daily_panel_creates_explicit_gap_rows():
    df = _make_single_location_df(n=20, gap_at=5)
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])

    assert len(panel) == 20  # full calendar range, including the missing day
    gap_row = panel[panel["date"] == pd.Timestamp("2024-01-06")]
    assert gap_row["temperature_celsius"].isna().all()


def test_build_daily_panel_averages_same_day_duplicates():
    dates = pd.to_datetime(["2024-01-01 08:00", "2024-01-01 20:00", "2024-01-02 08:00"])
    df = pd.DataFrame({
        "country": ["X"] * 3,
        "location_name": ["Y"] * 3,
        "last_updated_local_dt": dates,
        "temperature_celsius": [10.0, 20.0, 15.0],
    })
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])

    assert len(panel) == 2
    day1 = panel[panel["date"] == pd.Timestamp("2024-01-01")]
    assert day1["temperature_celsius"].iloc[0] == 15.0  # mean of 10 and 20


def test_lag_features_use_exact_prior_day_value():
    df = _make_single_location_df(n=20)
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])
    feat = fe.add_lag_and_rolling_features(
        panel, target_col="temperature_celsius", lags=[1, 2, 7], rolling_windows=[7]
    )

    row = feat.iloc[10]  # date 2024-01-11, value 10.0
    assert row["temperature_celsius_lag1"] == 9.0
    assert row["temperature_celsius_lag2"] == 8.0
    assert row["temperature_celsius_lag7"] == 3.0


def test_rolling_mean_excludes_current_day():
    df = _make_single_location_df(n=20)
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])
    feat = fe.add_lag_and_rolling_features(
        panel, target_col="temperature_celsius", lags=[1], rolling_windows=[7]
    )

    row = feat.iloc[10]  # date 2024-01-11, value 10.0
    # window should cover the 7 days BEFORE this row: values 3..9 -> mean 6.0
    assert row["temperature_celsius_rollmean7"] == 6.0
    # explicitly NOT including today's value of 10.0
    assert row["temperature_celsius_rollmean7"] != pytest.approx(
        np.mean([4, 5, 6, 7, 8, 9, 10])
    )


def test_lag_features_respect_location_group_boundaries():
    """A lag feature for location B must never pull a value from location A,
    even if their date ranges overlap and rows are adjacent after sorting.
    """
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame({
        "country": ["A"] * 5 + ["B"] * 5,
        "location_name": ["A"] * 5 + ["B"] * 5,
        "last_updated_local_dt": list(dates) * 2,
        "temperature_celsius": [0.0, 1.0, 2.0, 3.0, 4.0, 100.0, 101.0, 102.0, 103.0, 104.0],
    })
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])
    feat = fe.add_lag_and_rolling_features(
        panel, target_col="temperature_celsius", lags=[1], rolling_windows=[]
    )

    b_first_row = feat[(feat["location_name"] == "B") & (feat["date"] == dates[0])]
    assert b_first_row["temperature_celsius_lag1"].isna().all()  # no prior day for B at all

    b_second_row = feat[(feat["location_name"] == "B") & (feat["date"] == dates[1])]
    assert b_second_row["temperature_celsius_lag1"].iloc[0] == 100.0  # B's own prior value, not A's


def test_calendar_features_are_deterministic_not_leaked_from_data():
    df = _make_single_location_df(n=5)
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])
    feat = fe.add_lag_and_rolling_features(panel, target_col="temperature_celsius", lags=[1], rolling_windows=[])

    assert feat.iloc[0]["day_of_year"] == 1  # Jan 1
    assert feat.iloc[0]["month"] == 1
    assert "doy_sin" in feat.columns and "doy_cos" in feat.columns


def test_chronological_split_uses_global_date_cutoff_across_locations():
    """Both locations must share the same absolute date cutoffs -- otherwise
    a pooled model could see location B's 'future' dates in location A's
    training rows.
    """
    dates_a = pd.date_range("2024-01-01", periods=100, freq="D")
    dates_b = pd.date_range("2024-01-01", periods=100, freq="D")
    df = pd.DataFrame({
        "country": ["A"] * 100 + ["B"] * 100,
        "location_name": ["A"] * 100 + ["B"] * 100,
        "last_updated_local_dt": list(dates_a) + list(dates_b),
        "temperature_celsius": list(range(100)) + list(range(100)),
    })
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])
    train, val, test = fe.chronological_split(panel, test_days=10, val_days=10)

    # the max train date for A must equal the max train date for B
    max_train_a = train[train["location_name"] == "A"]["date"].max()
    max_train_b = train[train["location_name"] == "B"]["date"].max()
    assert max_train_a == max_train_b

    # no overlap in dates across splits
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()


def test_chronological_split_produces_no_row_overlap():
    df = _make_single_location_df(n=100)
    panel = fe.build_daily_panel(df, value_cols=["temperature_celsius"])
    train, val, test = fe.chronological_split(panel, test_days=20, val_days=20)

    assert len(train) + len(val) + len(test) == len(panel)
    assert set(train["date"]).isdisjoint(set(val["date"]))
    assert set(val["date"]).isdisjoint(set(test["date"]))
    assert set(train["date"]).isdisjoint(set(test["date"]))
