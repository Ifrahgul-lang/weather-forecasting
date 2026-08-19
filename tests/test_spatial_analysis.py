"""Unit tests for src/spatial_analysis.py."""

import numpy as np
import pandas as pd
import pytest

from src import spatial_analysis as sa


def test_classify_climate_zone_boundaries():
    assert sa.classify_climate_zone(0.0) == "Equatorial (<10°)"
    assert sa.classify_climate_zone(9.9) == "Equatorial (<10°)"
    assert sa.classify_climate_zone(10.0) == "Tropical (10-23.5°)"
    assert sa.classify_climate_zone(23.4) == "Tropical (10-23.5°)"
    assert sa.classify_climate_zone(23.5) == "Subtropical (23.5-40°)"
    assert sa.classify_climate_zone(39.9) == "Subtropical (23.5-40°)"
    assert sa.classify_climate_zone(40.0) == "Temperate (40-60°)"
    assert sa.classify_climate_zone(59.9) == "Temperate (40-60°)"
    assert sa.classify_climate_zone(60.0) == "Polar (>60°)"


def test_classify_climate_zone_uses_absolute_latitude():
    """Southern hemisphere at -35 should classify the same as +35 -- climate
    zones are symmetric around the equator.
    """
    assert sa.classify_climate_zone(-35.0) == sa.classify_climate_zone(35.0)


def test_add_climate_zone_adds_correct_column():
    df = pd.DataFrame({"latitude": [0.0, 45.0, -70.0]})
    out = sa.add_climate_zone(df)

    assert list(out["climate_zone"]) == [
        "Equatorial (<10°)", "Temperate (40-60°)", "Polar (>60°)",
    ]


def test_aggregate_by_region_computes_correct_means():
    df = pd.DataFrame({
        "region": ["A", "A", "B", "B"],
        "temp": [10.0, 20.0, 30.0, 40.0],
    })
    result = sa.aggregate_by_region(df, "region", ["temp"], agg="mean")

    assert result.loc["A", "temp"] == 15.0
    assert result.loc["B", "temp"] == 35.0


def test_cluster_locations_separates_distinct_climate_groups():
    """Two obviously distinct climate profiles (hot+humid vs cold+dry)
    should land in different clusters.
    """
    rng = np.random.default_rng(0)
    hot_humid = pd.DataFrame({
        "location_name": [f"hot_{i}" for i in range(20)],
        "mean_temp": rng.normal(30, 1, 20),
        "mean_humidity": rng.normal(80, 2, 20),
    })
    cold_dry = pd.DataFrame({
        "location_name": [f"cold_{i}" for i in range(20)],
        "mean_temp": rng.normal(0, 1, 20),
        "mean_humidity": rng.normal(20, 2, 20),
    })
    summary = pd.concat([hot_humid, cold_dry], ignore_index=True)

    clustered, model = sa.cluster_locations_by_climate(
        summary, feature_cols=["mean_temp", "mean_humidity"], n_clusters=2
    )

    hot_clusters = clustered[clustered["location_name"].str.startswith("hot")]["climate_cluster"]
    cold_clusters = clustered[clustered["location_name"].str.startswith("cold")]["climate_cluster"]

    # all hot-humid locations should share one cluster, all cold-dry another
    assert hot_clusters.nunique() == 1
    assert cold_clusters.nunique() == 1
    assert hot_clusters.iloc[0] != cold_clusters.iloc[0]


def test_cluster_locations_drops_rows_with_nan_features():
    summary = pd.DataFrame({
        "location_name": ["a", "b", "c"],
        "mean_temp": [10.0, np.nan, 30.0],
        "mean_humidity": [50.0, 60.0, 70.0],
    })
    clustered, _ = sa.cluster_locations_by_climate(
        summary, feature_cols=["mean_temp", "mean_humidity"], n_clusters=2
    )

    assert len(clustered) == 2  # 'b' dropped
    assert "b" not in clustered["location_name"].values


def test_describe_clusters_computes_mean_per_cluster():
    df = pd.DataFrame({
        "climate_cluster": [0, 0, 1, 1],
        "mean_temp": [10.0, 12.0, 30.0, 32.0],
    })
    result = sa.describe_clusters(df, feature_cols=["mean_temp"])

    assert result.loc[0, "mean_temp"] == 11.0
    assert result.loc[1, "mean_temp"] == 31.0
