"""Spatial / geographical analysis.

Three reusable pieces:
1. Latitude-band climate zone classification (the same transparent proxy
   used in the Phase 4 EDA notebook, formalized here so it's tested and
   reusable rather than redefined inline each time).
2. Regional aggregation -- summary stats by any grouping column.
3. Climate-based clustering (KMeans on standardized climate features) --
   an empirical alternative to the latitude-band proxy, letting the DATA
   define climate groupings rather than an analyst-chosen threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def classify_climate_zone(latitude: float) -> str:
    """Latitude-band climate zone -- a transparent, defensible proxy used
    because this dataset has no continent/climate column. Thresholds follow
    standard climatology conventions (tropics at 23.5 deg, the axial tilt).
    """
    lat = abs(latitude)
    if lat < 10:
        return "Equatorial (<10°)"
    if lat < 23.5:
        return "Tropical (10-23.5°)"
    if lat < 40:
        return "Subtropical (23.5-40°)"
    if lat < 60:
        return "Temperate (40-60°)"
    return "Polar (>60°)"


def add_climate_zone(df: pd.DataFrame, lat_col: str = "latitude") -> pd.DataFrame:
    df = df.copy()
    df["climate_zone"] = df[lat_col].apply(classify_climate_zone)
    return df


def aggregate_by_region(
    df: pd.DataFrame,
    region_col: str,
    value_cols: list[str],
    agg: str = "mean",
) -> pd.DataFrame:
    """Summary statistic per region for the given value columns. A thin
    wrapper, but centralizing it keeps every regional-comparison table in
    the notebooks computed identically.
    """
    return df.groupby(region_col, observed=True)[value_cols].agg(agg).round(3)


def cluster_locations_by_climate(
    location_summary: pd.DataFrame,
    feature_cols: list[str],
    n_clusters: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, KMeans]:
    """K-Means clustering of LOCATIONS (not individual observations) on
    their own summary climate statistics (e.g. mean temperature, mean
    humidity, temperature range).

    `location_summary` should have one row per location (e.g. the output of
    a groupby(['country','location_name']).agg(...) on the raw data) --
    clustering individual daily observations would cluster by weather-of-
    the-day, not by climate, which is a different (and less useful)
    question.

    Features are standardized before clustering since KMeans is
    scale-sensitive and temperature (range ~-30 to 50) and humidity
    (range 0-100) are on very different scales.
    """
    X = location_summary[feature_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X_scaled)

    result = location_summary.loc[X.index].copy()
    result["climate_cluster"] = labels
    return result, model


def describe_clusters(
    clustered_df: pd.DataFrame,
    feature_cols: list[str],
    cluster_col: str = "climate_cluster",
) -> pd.DataFrame:
    """Mean feature values per cluster -- turns opaque cluster IDs (0, 1,
    2...) into an interpretable profile table for the notebook to name
    (e.g. "hot, humid, low pressure" for one cluster).
    """
    return clustered_df.groupby(cluster_col, observed=True)[feature_cols].mean().round(2)
