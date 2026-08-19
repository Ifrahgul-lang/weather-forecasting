"""Unit tests for src/forecasting/baselines.py."""

import numpy as np
import pandas as pd

from src.forecasting import baselines


def test_naive_forecast_holds_last_train_value_flat():
    train = pd.DataFrame({"temperature_celsius": [10.0, 11.0, 12.0, 13.0]})
    test = pd.DataFrame({"temperature_celsius": [99.0, 99.0, 99.0]})  # actuals irrelevant to the forecast

    preds = baselines.naive_forecast(train, test, "temperature_celsius")

    assert (preds == 13.0).all()  # last train value, held flat -- not test values
    assert len(preds) == len(test)


def test_naive_forecast_ignores_test_set_values_entirely():
    """The defining property of a genuine forecast baseline: it must not
    peek at test-set actuals, even accidentally.
    """
    train = pd.DataFrame({"temperature_celsius": [5.0, 5.0, 5.0]})
    test = pd.DataFrame({"temperature_celsius": [-40.0, 100.0, 0.0]})  # wild, irrelevant values

    preds = baselines.naive_forecast(train, test, "temperature_celsius")

    assert (preds == 5.0).all()


def test_seasonal_naive_pulls_value_from_exact_season_offset():
    dates = pd.date_range("2023-01-01", periods=400, freq="D")
    train = pd.DataFrame({
        "date": dates,
        "temperature_celsius": np.arange(400, dtype=float),
    })
    test_date = pd.Timestamp("2024-01-05")  # 369 days after train start
    test = pd.DataFrame({"date": [test_date]})

    preds = baselines.seasonal_naive_forecast(
        train, test, "temperature_celsius", date_col="date", season_days=365
    )

    source_date = test_date - pd.Timedelta(days=365)
    expected = train.set_index("date").loc[source_date, "temperature_celsius"]
    assert preds.iloc[0] == expected


def test_seasonal_naive_returns_nan_when_train_history_too_short():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")  # far short of 365 days
    train = pd.DataFrame({"date": dates, "temperature_celsius": np.arange(30, dtype=float)})
    test = pd.DataFrame({"date": [pd.Timestamp("2024-02-01")]})

    preds = baselines.seasonal_naive_forecast(
        train, test, "temperature_celsius", date_col="date", season_days=365
    )

    assert preds.isna().all()
