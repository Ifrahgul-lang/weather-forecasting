"""Unit tests for src/forecasting/ensemble.py."""

import numpy as np
import pandas as pd
import pytest

from src import evaluation as ev
from src.forecasting import ensemble


def test_optimal_weights_favor_the_perfect_model():
    """If one model is exactly correct and another is pure noise, the
    optimizer should assign almost all weight to the perfect model.
    """
    rng = np.random.default_rng(0)
    actual = pd.Series(rng.normal(20, 5, 200))
    perfect = actual.copy()
    noisy = pd.Series(rng.normal(20, 15, 200))

    weights = ensemble.optimize_ensemble_weights(
        actual, {"perfect": perfect, "noisy": noisy}, ev.mae
    )

    assert weights["perfect"] > 0.95
    assert weights["noisy"] < 0.05


def test_optimal_weights_sum_to_one_and_are_nonnegative():
    rng = np.random.default_rng(1)
    actual = pd.Series(rng.normal(20, 5, 100))
    model_a = actual + rng.normal(0, 1, 100)
    model_b = actual + rng.normal(0, 2, 100)

    weights = ensemble.optimize_ensemble_weights(actual, {"a": model_a, "b": model_b}, ev.mae)

    assert weights["a"] >= 0 and weights["b"] >= 0
    assert weights["a"] + weights["b"] == pytest.approx(1.0, abs=1e-6)


def test_blending_anticorrelated_errors_beats_either_model_alone():
    """The scenario an ensemble is actually FOR: two models with errors that
    partly cancel out. A 50/50-ish blend should beat both individually.
    """
    rng = np.random.default_rng(2)
    n = 300
    actual = pd.Series(rng.normal(20, 5, n))
    # model_a overshoots on even days, model_b undershoots on even days (anti-correlated bias)
    bias = np.where(np.arange(n) % 2 == 0, 3.0, -3.0)
    model_a = actual + bias
    model_b = actual - bias

    weights = ensemble.optimize_ensemble_weights(actual, {"a": model_a, "b": model_b}, ev.mae)
    blended = ensemble.apply_ensemble_weights({"a": model_a, "b": model_b}, weights)

    mae_a = ev.mae(actual, model_a)
    mae_b = ev.mae(actual, model_b)
    mae_blend = ev.mae(actual, blended)

    assert mae_blend < mae_a
    assert mae_blend < mae_b
    assert weights["a"] == pytest.approx(0.5, abs=0.1)  # symmetric case -> roughly equal weight


def test_apply_ensemble_weights_reproduces_manual_weighted_sum():
    preds = {
        "a": pd.Series([10.0, 20.0, 30.0]),
        "b": pd.Series([12.0, 18.0, 33.0]),
    }
    weights = {"a": 0.7, "b": 0.3}

    blended = ensemble.apply_ensemble_weights(preds, weights)
    expected = preds["a"] * 0.7 + preds["b"] * 0.3

    pd.testing.assert_series_equal(blended, expected)


def test_optimize_handles_nan_rows_by_dropping_them():
    actual = pd.Series([10.0, 20.0, 30.0, 40.0])
    model_a = pd.Series([10.0, np.nan, 30.0, 40.0])  # one NaN
    model_b = pd.Series([11.0, 19.0, 29.0, 41.0])

    weights = ensemble.optimize_ensemble_weights(actual, {"a": model_a, "b": model_b}, ev.mae)

    assert set(weights.keys()) == {"a", "b"}
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_optimize_falls_back_to_equal_weights_when_no_valid_rows():
    actual = pd.Series([np.nan, np.nan])
    model_a = pd.Series([1.0, 2.0])
    model_b = pd.Series([3.0, 4.0])

    weights = ensemble.optimize_ensemble_weights(actual, {"a": model_a, "b": model_b}, ev.mae)

    assert weights == {"a": 0.5, "b": 0.5}
