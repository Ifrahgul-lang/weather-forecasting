"""Unit tests for src/forecasting/statistical_models.py."""

import numpy as np
import pandas as pd

from src.forecasting import statistical_models as sm


def _make_series(n_days: int, seasonal_periods: int = 30):
    """Synthetic seasonal series so Holt-Winters has something real to fit."""
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)
    values = 20 + 5 * np.sin(2 * np.pi * t / seasonal_periods) + 0.01 * t
    return pd.DataFrame({"date": dates, "temperature_celsius": values})


def test_falls_back_to_trend_only_with_insufficient_seasonal_history():
    """With < 2 full seasonal cycles, the model must NOT force a seasonal
    fit -- this is the exact scenario this dataset is in for annual
    seasonality (2.24 years of history, 365-day season).
    """
    df = _make_series(n_days=100, seasonal_periods=30)
    train = df.iloc[:80]
    test = df.iloc[80:]

    preds, fit_info = sm.holt_winters_forecast(
        train, test, "temperature_celsius", seasonal_periods=365, trend="add", seasonal="add"
    )

    assert fit_info["seasonal_used"] is False
    assert fit_info["fallback_reason"] is not None
    assert not preds.isna().all()  # still produces a usable forecast


def test_uses_seasonal_component_with_sufficient_history():
    df = _make_series(n_days=200, seasonal_periods=30)
    train = df.iloc[:150]
    test = df.iloc[150:]

    preds, fit_info = sm.holt_winters_forecast(
        train, test, "temperature_celsius", seasonal_periods=30, trend="add", seasonal="add"
    )

    assert fit_info["seasonal_used"] is True
    assert fit_info["fallback_reason"] is None
    assert not preds.isna().all()


def test_forecast_length_matches_test_length():
    df = _make_series(n_days=100)
    train = df.iloc[:70]
    test = df.iloc[70:]

    preds, _ = sm.holt_winters_forecast(
        train, test, "temperature_celsius", seasonal_periods=None, trend="add", seasonal=None
    )

    assert len(preds) == len(test)


def test_no_seasonal_requested_skips_seasonal_entirely():
    df = _make_series(n_days=100)
    train = df.iloc[:70]
    test = df.iloc[70:]

    preds, fit_info = sm.holt_winters_forecast(
        train, test, "temperature_celsius", seasonal_periods=None, trend="add", seasonal=None
    )

    assert fit_info["seasonal_used"] is False
    assert fit_info["requested_seasonal_periods"] is None
