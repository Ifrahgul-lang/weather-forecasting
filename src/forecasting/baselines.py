"""Baseline forecasters: naive persistence and seasonal naive.

These exist to answer one question before anything fancier is trusted: is a
statistical or ML model actually adding value, or would "predict tomorrow =
today" do just as well? Every other model in this project is compared
against these, not just against each other.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def naive_forecast(train: pd.DataFrame, test: pd.DataFrame, target_col: str) -> pd.Series:
    """Persistence baseline: predict each test-period value as the last
    known TRAIN value (held constant across the whole test horizon).

    This is deliberately not "predict using yesterday's actual test value"
    (which would use test-set information) -- a genuine forecast horizon
    means everything after the train cutoff is unknown, so persistence
    forecasts forward from the last train observation and holds it flat.
    """
    last_known = train[target_col].dropna().iloc[-1] if train[target_col].notna().any() else np.nan
    return pd.Series(last_known, index=test.index)


def seasonal_naive_forecast(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
    date_col: str,
    season_days: int = 365,
) -> pd.Series:
    """Seasonal naive: predict each test date's value as the TRAIN value
    from exactly `season_days` earlier (e.g. "same day last year").

    Returns NaN for test dates where train doesn't reach back far enough --
    surfaced explicitly rather than silently falling back to another method.
    """
    train_by_date = train.set_index(date_col)[target_col]

    predictions = []
    for date in test[date_col]:
        source_date = date - pd.Timedelta(days=season_days)
        predictions.append(train_by_date.get(source_date, np.nan))

    return pd.Series(predictions, index=test.index)
