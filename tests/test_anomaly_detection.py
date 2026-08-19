"""Unit tests for src/anomaly_detection.py."""

import numpy as np
import pandas as pd
import pytest

from src import anomaly_detection as ad


def _make_two_location_df(n_per_loc: int = 40) -> pd.DataFrame:
    """Cold city around 5C, hot city around 30C, both tight distributions,
    with one deliberately injected outlier in each.
    """
    rng = np.random.default_rng(42)
    cold = rng.normal(loc=5.0, scale=1.0, size=n_per_loc)
    hot = rng.normal(loc=30.0, scale=1.0, size=n_per_loc)
    cold[0] = 25.0   # anomalous for the cold city, but a normal hot-city value
    hot[0] = 5.0      # anomalous for the hot city, but a normal cold-city value

    df = pd.DataFrame({
        "country": ["ColdLand"] * n_per_loc + ["HotLand"] * n_per_loc,
        "location_name": ["Chilltown"] * n_per_loc + ["Sunbury"] * n_per_loc,
        "temperature_celsius": np.concatenate([cold, hot]),
    })
    return df


def test_location_relative_zscore_flags_relative_not_absolute_extremes():
    df = _make_two_location_df()
    out = ad.compute_location_relative_zscores(df, ["temperature_celsius"], min_group_size=10)

    chilltown_injected = out[(out["location_name"] == "Chilltown")].iloc[0]
    sunbury_injected = out[(out["location_name"] == "Sunbury")].iloc[0]

    # 25C is a huge z-score for the cold city...
    assert chilltown_injected["temperature_celsius_zscore"] > 3
    # ...even though 25C would be unremarkable in absolute terms for many places
    assert sunbury_injected["temperature_celsius_zscore"] < -3


def test_zscore_is_nan_for_small_groups():
    df = pd.DataFrame({
        "country": ["Nowhere"] * 5,
        "location_name": ["Tiny"] * 5,
        "temperature_celsius": [10.0, 11.0, 9.0, 10.5, 9.5],
    })
    out = ad.compute_location_relative_zscores(df, ["temperature_celsius"], min_group_size=30)

    assert out["temperature_celsius_zscore"].isna().all()


def test_iqr_anomalies_are_computed_per_location_not_globally():
    """A global IQR would flag most of the cold city's normal values as
    outliers relative to the hot city's range. Per-location IQR must not.
    """
    df = _make_two_location_df()
    result = ad.detect_iqr_anomalies(df, "temperature_celsius", min_group_size=10)

    # Only the two deliberately injected points should be flagged (or very few others)
    assert result.n_anomalies <= 4
    # the injected outliers must be among the flagged points
    chilltown_first_idx = df[df["location_name"] == "Chilltown"].index[0]
    sunbury_first_idx = df[df["location_name"] == "Sunbury"].index[0]
    assert result.is_anomaly.loc[chilltown_first_idx]
    assert result.is_anomaly.loc[sunbury_first_idx]


def test_iqr_excludes_small_groups_from_evaluation():
    df = pd.DataFrame({
        "country": ["Nowhere"] * 5,
        "location_name": ["Tiny"] * 5,
        "temperature_celsius": [10.0, 11.0, 9.0, 10.5, 100.0],  # 100 is wild but group is tiny
    })
    result = ad.detect_iqr_anomalies(df, "temperature_celsius", min_group_size=30)

    assert result.n_evaluated == 0
    assert result.n_anomalies == 0


def test_isolation_forest_flags_multivariate_outlier():
    rng = np.random.default_rng(0)
    n = 200
    normal_temp_z = rng.normal(0, 1, n)
    normal_humidity_z = rng.normal(0, 1, n)
    # inject one point that's unremarkable on each axis alone but an unusual combination
    df = pd.DataFrame({
        "temperature_celsius_zscore": np.concatenate([normal_temp_z, [3.5]]),
        "humidity_zscore": np.concatenate([normal_humidity_z, [3.5]]),
    })
    result = ad.detect_isolation_forest_anomalies(
        df, ["temperature_celsius_zscore", "humidity_zscore"], contamination=0.02
    )

    assert result.is_anomaly.iloc[-1]  # the injected combined-outlier point is flagged
    assert result.n_evaluated == n + 1


def test_isolation_forest_excludes_rows_with_nan_features():
    df = pd.DataFrame({
        "a_zscore": [0.1, 0.2, np.nan, 0.3, 0.15] * 10,
        "b_zscore": [0.1, 0.2, 0.1, np.nan, 0.15] * 10,
    })
    result = ad.detect_isolation_forest_anomalies(df, ["a_zscore", "b_zscore"], contamination=0.1)

    assert result.n_evaluated == 30  # 3 of every 5 rows are complete
    assert not result.is_anomaly.iloc[2]  # NaN row must never be flagged True
    assert not result.is_anomaly.iloc[3]


def test_compare_anomaly_methods_computes_correct_overlap():
    mask_a = pd.Series([True, True, False, False, True])
    mask_b = pd.Series([True, False, False, True, True])

    stats = ad.compare_anomaly_methods(mask_a, mask_b, "iqr", "iforest")

    assert stats["iqr_total"] == 3
    assert stats["iforest_total"] == 3
    assert stats["flagged_by_both"] == 2   # indices 0, 4
    assert stats["only_iqr"] == 1          # index 1
    assert stats["only_iforest"] == 1      # index 3
    assert stats["jaccard_similarity"] == pytest.approx(2 / 4)


def test_summarize_anomalies_by_counts_and_sorts():
    df = pd.DataFrame({"condition_text": ["Sunny", "Rain", "Rain", "Fog", "Rain"]})
    mask = pd.Series([True, True, True, False, True])

    out = ad.summarize_anomalies_by(df, mask, "condition_text")

    assert out.iloc[0] == 3  # "Rain" most common
    assert out.index[0] == "Rain"
