"""Unit tests for src/feature_importance.py."""

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src import feature_importance as fi


@pytest.fixture
def fitted_model_and_data():
    """A model where feature 'a' is strongly predictive and 'b' is pure
    noise -- lets tests assert the correct feature ends up ranked first.
    """
    rng = np.random.default_rng(42)
    n = 500
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)  # noise, unrelated to target
    y = 5 * a + rng.normal(0, 0.1, n)  # target driven almost entirely by 'a'

    X = pd.DataFrame({"a": a, "b": b})
    model = XGBRegressor(n_estimators=100, max_depth=3, random_state=42)
    model.fit(X, y)
    return model, X, pd.Series(y)


def test_xgb_native_importance_ranks_predictive_feature_first(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    result = fi.xgb_native_importance(model, list(X.columns))

    assert result.iloc[0]["feature"] == "a"
    assert result.iloc[0]["importance"] > result.iloc[1]["importance"]


def test_permutation_importance_ranks_predictive_feature_first(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    result = fi.compute_permutation_importance(model, X, y, n_repeats=5)

    assert result.iloc[0]["feature"] == "a"
    assert result.iloc[0]["importance_mean"] > result.iloc[1]["importance_mean"]


def test_permutation_importance_noise_feature_is_near_zero(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    result = fi.compute_permutation_importance(model, X, y, n_repeats=5)

    noise_row = result[result["feature"] == "b"].iloc[0]
    predictive_row = result[result["feature"] == "a"].iloc[0]
    assert noise_row["importance_mean"] < predictive_row["importance_mean"] * 0.2


def test_shap_importance_ranks_predictive_feature_first(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    result = fi.compute_shap_importance(model, X)

    assert result.iloc[0]["feature"] == "a"
    assert result.iloc[0]["mean_abs_shap"] > result.iloc[1]["mean_abs_shap"]


def test_shap_importance_subsamples_large_input(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    big_X = pd.concat([X] * 10, ignore_index=True)  # 5000 rows

    result = fi.compute_shap_importance(model, big_X, max_samples=100)

    assert result.iloc[0]["feature"] == "a"  # still correct despite subsampling


def test_compare_importance_methods_agree_on_dominant_feature(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    xgb_df = fi.xgb_native_importance(model, list(X.columns))
    perm_df = fi.compute_permutation_importance(model, X, y, n_repeats=5)
    shap_df = fi.compute_shap_importance(model, X)

    comparison = fi.compare_importance_methods(xgb_df, perm_df, shap_df)

    top_row = comparison[comparison["xgb_rank"] == 1].iloc[0]
    assert top_row["feature"] == "a"
    assert top_row["perm_rank"] == 1
    assert top_row["shap_rank"] == 1

    # all three methods agreeing perfectly on a 2-feature case -> correlation should be 1.0
    assert comparison.attrs["spearman_xgb_perm"] == pytest.approx(1.0)
