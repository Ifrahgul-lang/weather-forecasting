"""Unit tests for src/evaluation.py."""

import numpy as np
import pandas as pd
import pytest

from src import evaluation as ev


def test_mae_computes_correct_value():
    y_true = pd.Series([10.0, 20.0, 30.0])
    y_pred = pd.Series([12.0, 18.0, 33.0])
    assert ev.mae(y_true, y_pred) == pytest.approx((2 + 2 + 3) / 3)


def test_rmse_penalizes_large_errors_more_than_mae():
    y_true = pd.Series([10.0, 10.0, 10.0, 10.0])
    y_pred = pd.Series([10.0, 10.0, 10.0, 20.0])  # one big miss

    assert ev.rmse(y_true, y_pred) > ev.mae(y_true, y_pred)


def test_mae_and_rmse_ignore_nan_pairs():
    y_true = pd.Series([10.0, np.nan, 30.0])
    y_pred = pd.Series([12.0, 99.0, 33.0])

    assert ev.mae(y_true, y_pred) == pytest.approx((2 + 3) / 2)


def test_mape_excludes_near_zero_actuals():
    y_true = pd.Series([0.1, 0.2, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    y_pred = pd.Series([10.0, 10.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0])  # first two would blow up MAPE

    result = ev.mape(y_true, y_pred, zero_threshold=1.0)

    # only the 6 values >= 1.0 should be used
    expected = np.mean([
        abs((40-45)/40), abs((50-55)/50), abs((60-65)/60),
        abs((70-75)/70), abs((80-85)/80), abs((90-95)/90),
    ]) * 100
    assert result == pytest.approx(expected)


def test_mape_returns_none_when_too_few_qualifying_points():
    y_true = pd.Series([0.1, 0.2, 0.3])  # all below threshold
    y_pred = pd.Series([1.0, 1.0, 1.0])

    assert ev.mape(y_true, y_pred, zero_threshold=1.0) is None


def test_evaluate_forecast_produces_expected_keys():
    y_true = pd.Series([10.0, 20.0, 30.0])
    y_pred = pd.Series([11.0, 19.0, 31.0])

    row = ev.evaluate_forecast(y_true, y_pred, "TestModel", train_time_s=1.5, predict_time_s=0.01)

    assert row["Model"] == "TestModel"
    assert row["MAE"] == pytest.approx(1.0)
    assert row["Training Time (s)"] == 1.5
    assert row["N Evaluated"] == 3


def test_build_comparison_table_sorts_by_mae():
    rows = [
        {"Model": "Bad", "MAE": 5.0, "RMSE": 6.0, "MAPE": 10.0},
        {"Model": "Good", "MAE": 1.0, "RMSE": 1.5, "MAPE": 3.0},
    ]
    table = ev.build_comparison_table(rows)

    assert table.iloc[0]["Model"] == "Good"
    assert table.iloc[1]["Model"] == "Bad"
