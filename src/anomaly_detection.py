"""Anomaly detection for weather observations.

Two deliberately different methods, compared rather than blended:

1. **Per-location IQR** on raw values -- univariate, one variable at a time,
   bounds computed WITHIN each (country, location_name) group. This is the
   key methodological choice: a global IQR on temperature would flag
   Nairobi's normal ~20C days as outliers relative to Bangkok's ~30C, which
   is wrong -- it's not anomalous weather, it's a different climate. Per-
   location bounds ask "is this unusual for THIS place", which is the
   question that actually matters for weather-event anomaly detection.

2. **Isolation Forest on per-location z-scores** -- multivariate, looks at
   several variables together (e.g. simultaneously hot + dry + windy), and
   like the IQR method operates on location-relative values (z-scores
   computed within each location's own history) so the same "unusual for
   THIS place" question applies, but can catch combinations no single-
   variable method would flag.

Neither method's flag is treated as ground truth. anomaly_detection.py only
flags; explaining WHY (genuine extreme event vs. remaining data issue) is
done downstream by cross-referencing condition_text, location, and timing --
see notebooks/03_anomaly_detection.ipynb.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

DEFAULT_GROUP_COLS = ["country", "location_name"]


def compute_location_relative_zscores(
    df: pd.DataFrame,
    columns: list[str],
    group_cols: list[str] = DEFAULT_GROUP_COLS,
    min_group_size: int = 30,
) -> pd.DataFrame:
    """Add `<column>_zscore` columns computed WITHIN each location group.

    Locations with fewer than `min_group_size` records get NaN z-scores
    (rather than a z-score computed from a handful of points, which is
    unstable and not meaningful) -- explicitly surfaced, not silently
    produced as a misleading number.
    """
    df = df.copy()
    group_sizes = df.groupby(group_cols, observed=True)[columns[0]].transform("size")

    for col in columns:
        grouped = df.groupby(group_cols, observed=True)[col]
        mean = grouped.transform("mean")
        std = grouped.transform("std")
        z = (df[col] - mean) / std
        z = z.where((std > 0) & (group_sizes >= min_group_size))
        df[f"{col}_zscore"] = z

    return df


@dataclass
class IQRAnomalyResult:
    column: str
    is_anomaly: pd.Series
    bounds_by_group: pd.DataFrame  # columns: group_cols..., lower, upper, n
    n_anomalies: int = 0
    n_evaluated: int = 0

    def summary(self) -> str:
        pct = 100 * self.n_anomalies / self.n_evaluated if self.n_evaluated else 0.0
        return (
            f"IQR anomalies in '{self.column}': {self.n_anomalies} / "
            f"{self.n_evaluated} evaluated ({pct:.2f}%)"
        )


def detect_iqr_anomalies(
    df: pd.DataFrame,
    column: str,
    group_cols: list[str] = DEFAULT_GROUP_COLS,
    multiplier: float = 1.5,
    min_group_size: int = 30,
) -> IQRAnomalyResult:
    """Flag values outside [Q1 - multiplier*IQR, Q3 + multiplier*IQR],
    computed separately WITHIN each location group.

    Groups smaller than min_group_size are excluded from evaluation (their
    IQR would be unstable) rather than silently flagged or unflagged.
    """
    group_sizes = df.groupby(group_cols, observed=True)[column].transform("size")
    eligible = group_sizes >= min_group_size

    q1 = df.groupby(group_cols, observed=True)[column].transform("quantile", 0.25)
    q3 = df.groupby(group_cols, observed=True)[column].transform("quantile", 0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    is_anomaly = pd.Series(False, index=df.index)
    valid = eligible & df[column].notna()
    is_anomaly.loc[valid] = (df.loc[valid, column] < lower.loc[valid]) | (
        df.loc[valid, column] > upper.loc[valid]
    )

    bounds_by_group = (
        df.loc[eligible]
        .groupby(group_cols, observed=True)[column]
        .agg(lower_bound=lambda s: s.quantile(0.25) - multiplier * (s.quantile(0.75) - s.quantile(0.25)),
             upper_bound=lambda s: s.quantile(0.75) + multiplier * (s.quantile(0.75) - s.quantile(0.25)),
             n="count")
        .reset_index()
    )

    result = IQRAnomalyResult(
        column=column,
        is_anomaly=is_anomaly,
        bounds_by_group=bounds_by_group,
        n_anomalies=int(is_anomaly.sum()),
        n_evaluated=int(valid.sum()),
    )
    logger.info(result.summary())
    return result


@dataclass
class IsolationForestResult:
    feature_columns: list[str]
    is_anomaly: pd.Series
    anomaly_score: pd.Series  # lower = more anomalous (raw IsolationForest score)
    n_anomalies: int = 0
    n_evaluated: int = 0
    contamination: float = 0.0

    def summary(self) -> str:
        pct = 100 * self.n_anomalies / self.n_evaluated if self.n_evaluated else 0.0
        return (
            f"Isolation Forest anomalies across {self.feature_columns}: "
            f"{self.n_anomalies} / {self.n_evaluated} evaluated ({pct:.2f}%), "
            f"contamination={self.contamination}"
        )


def detect_isolation_forest_anomalies(
    df: pd.DataFrame,
    feature_columns: list[str],
    contamination: float = 0.02,
    random_state: int = 42,
    n_estimators: int = 200,
) -> IsolationForestResult:
    """Multivariate anomaly detection via Isolation Forest.

    Expects feature_columns to already be location-relative (e.g. z-scores
    from compute_location_relative_zscores) -- Isolation Forest has no
    notion of "location" on its own, so if raw values were passed in it
    would just relearn "Norway is cold", not find genuine anomalies.

    Rows with any NaN feature are excluded from evaluation.
    """
    valid = df[feature_columns].notna().all(axis=1)
    X = df.loc[valid, feature_columns].to_numpy()

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    predictions = model.fit_predict(X)  # -1 = anomaly, 1 = normal
    scores = model.decision_function(X)

    is_anomaly = pd.Series(False, index=df.index)
    is_anomaly.loc[valid] = predictions == -1

    anomaly_score = pd.Series(np.nan, index=df.index)
    anomaly_score.loc[valid] = scores

    result = IsolationForestResult(
        feature_columns=feature_columns,
        is_anomaly=is_anomaly,
        anomaly_score=anomaly_score,
        n_anomalies=int(is_anomaly.sum()),
        n_evaluated=int(valid.sum()),
        contamination=contamination,
    )
    logger.info(result.summary())
    return result


def compare_anomaly_methods(
    mask_a: pd.Series, mask_b: pd.Series, name_a: str = "method_a", name_b: str = "method_b"
) -> dict:
    """Compute overlap statistics between two boolean anomaly masks.

    Returns counts, not just a single agreement percentage, because "how
    much do these two methods agree" is genuinely ambiguous with unequal
    flag rates -- Jaccard, and each method's flagged-by-only-that-method
    count, tell different parts of the story.
    """
    both = mask_a & mask_b
    only_a = mask_a & ~mask_b
    only_b = mask_b & ~mask_a
    either = mask_a | mask_b

    jaccard = int(both.sum()) / int(either.sum()) if either.sum() else 0.0

    return {
        f"{name_a}_total": int(mask_a.sum()),
        f"{name_b}_total": int(mask_b.sum()),
        "flagged_by_both": int(both.sum()),
        f"only_{name_a}": int(only_a.sum()),
        f"only_{name_b}": int(only_b.sum()),
        "jaccard_similarity": round(jaccard, 4),
    }


def summarize_anomalies_by(
    df: pd.DataFrame, anomaly_mask: pd.Series, group_col: str, top_n: int = 15
) -> pd.Series:
    """Count anomalies by an arbitrary grouping column (location, condition,
    month, etc.), sorted descending. A thin wrapper, but centralizing it
    keeps every "which X has the most anomalies" question in the notebook
    computed the same way.
    """
    return df.loc[anomaly_mask, group_col].value_counts().head(top_n)
