"""Leakage-safe feature engineering for time-series forecasting.

Two-step design:

1. **build_daily_panel** -- collapse the raw (irregular, ~1 obs/day/location)
   records onto a REGULAR daily calendar per location, with explicit NaN for
   missing days. This matters: a naive `.shift(1)` on the raw irregular data
   would grab "the previous available record" which might be 3 days ago
   after a gap -- silently wrong. Reindexing to a full daily calendar first
   makes shift(1) actually mean "yesterday."

2. **add_lag_and_rolling_features** -- lag and rolling features computed
   strictly on `shift(1)` of the target, i.e. every feature for the row at
   time t uses only information dated < t. This is asserted, not just
   assumed -- see tests/test_feature_engineering.py::test_no_leakage_*.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_daily_panel(
    df: pd.DataFrame,
    value_cols: list[str],
    group_cols: list[str] = ("country", "location_name"),
    date_col: str = "last_updated_local_dt",
) -> pd.DataFrame:
    """Collapse raw records onto a regular daily calendar per location.

    Multiple records on the same calendar day are averaged. Missing days are
    reindexed in explicitly as NaN rows -- gaps are visible, not silently
    skipped (which would corrupt lag arithmetic).

    Returns a DataFrame indexed by [*group_cols, "date"], sorted, with one
    row per (location, calendar day) in the location's own min..max range.
    """
    group_cols = list(group_cols)
    work = df[[*group_cols, date_col, *value_cols]].copy()
    work["date"] = pd.to_datetime(work[date_col]).dt.normalize()

    daily = (
        work.groupby([*group_cols, "date"], observed=True)[value_cols]
        .mean()
        .reset_index()
    )

    panels = []
    for keys, grp in daily.groupby(group_cols, observed=True):
        grp = grp.sort_values("date").set_index("date")
        full_range = pd.date_range(grp.index.min(), grp.index.max(), freq="D")
        grp = grp.reindex(full_range)
        grp.index.name = "date"
        if not isinstance(keys, tuple):
            keys = (keys,)
        for col, val in zip(group_cols, keys):
            grp[col] = val
        panels.append(grp.reset_index())

    panel = pd.concat(panels, ignore_index=True)
    panel = panel.sort_values([*group_cols, "date"]).reset_index(drop=True)
    return panel


def add_lag_and_rolling_features(
    panel: pd.DataFrame,
    target_col: str,
    group_cols: list[str] = ("country", "location_name"),
    lags: list[int] = (1, 2, 3, 7, 14),
    rolling_windows: list[int] = (7, 14, 30),
) -> pd.DataFrame:
    """Add lag and rolling-statistic features, all leakage-safe by construction.

    Every feature for the row at date t is computed from
    `panel[target_col].shift(k)` for k >= 1 within the same location group --
    i.e. strictly from dates < t. Rolling statistics are computed on the
    shift(1) series (so a "7-day rolling mean" at t means "mean of the 7
    days ending yesterday", never including today).
    """
    panel = panel.sort_values([*group_cols, "date"]).copy()
    grouped_target = panel.groupby(list(group_cols), observed=True)[target_col]

    for lag in lags:
        panel[f"{target_col}_lag{lag}"] = grouped_target.shift(lag)

    shifted = grouped_target.shift(1)  # "yesterday and earlier" base series
    panel["_shifted_target"] = shifted
    grouped_shifted = panel.groupby(list(group_cols), observed=True)["_shifted_target"]

    for window in rolling_windows:
        panel[f"{target_col}_rollmean{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=max(2, window // 2)).mean()
        )
        panel[f"{target_col}_rollstd{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=max(2, window // 2)).std()
        )

    panel = panel.drop(columns=["_shifted_target"])

    # Calendar features (known in advance for any future date -- never leak)
    panel["day_of_year"] = panel["date"].dt.dayofyear
    panel["month"] = panel["date"].dt.month
    panel["doy_sin"] = np.sin(2 * np.pi * panel["day_of_year"] / 365.25)
    panel["doy_cos"] = np.cos(2 * np.pi * panel["day_of_year"] / 365.25)

    return panel


def chronological_split(
    panel: pd.DataFrame,
    date_col: str = "date",
    test_days: int = 60,
    val_days: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a (possibly multi-location) panel chronologically: the same
    global date cutoffs apply to every location, so no location's "future"
    ever appears in another location's "past" -- and no shuffling, ever.
    """
    max_date = panel[date_col].max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    train = panel[panel[date_col] < val_start]
    val = panel[(panel[date_col] >= val_start) & (panel[date_col] < test_start)]
    test = panel[panel[date_col] >= test_start]
    return train, val, test
