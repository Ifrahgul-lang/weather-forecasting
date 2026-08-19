"""Statistical forecasting: Holt-Winters exponential smoothing.

Why not SARIMA: SARIMA with a 365-day seasonal period is extremely expensive
to fit (the seasonal AR/MA polynomial has to account for lag-365 terms) and,
per the Phase 1 audit, this dataset has ~2.24 years of history -- barely 2
full annual cycles. A seasonal SARIMA fit on 2 cycles produces seasonal
parameter estimates with very little data supporting them. Holt-Winters
with an explicit trend + optional seasonal component is cheaper, more
robust with limited seasonal history, and -- critically -- we report
whether the seasonal component was even usable rather than silently forcing
one, per the assessment's requirement to select models based on what the
data actually supports, not to maximize model count.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

logger = logging.getLogger(__name__)


def holt_winters_forecast(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
    seasonal_periods: int | None = 365,
    trend: str = "add",
    seasonal: str | None = "add",
) -> tuple[pd.Series, dict]:
    """Fit Holt-Winters on the train series, forecast len(test) steps ahead.

    Returns (predictions, fit_info). fit_info explicitly records whether the
    requested seasonal component was actually used -- if train doesn't have
    at least 2 full seasonal cycles, statsmodels' seasonal fit becomes
    unreliable or fails outright, and we fall back to trend-only rather than
    silently returning garbage or crashing.
    """
    series = train.set_index(pd.DatetimeIndex(train["date"]))[target_col].dropna()
    series = series.asfreq("D")  # explicit daily frequency -- avoids ambiguous
    # index-frequency warnings/behavior in statsmodels and ensures forecast()
    # produces exactly one prediction per calendar day, matching how `test`
    # is constructed. Any gap days introduced by asfreq are interpolated
    # linearly -- Holt-Winters cannot fit through NaN values in the series.
    series = series.interpolate(limit_direction="both")
    fit_info = {
        "requested_seasonal_periods": seasonal_periods,
        "train_length_days": len(series),
        "seasonal_cycles_available": (
            len(series) / seasonal_periods if seasonal_periods else None
        ),
        "seasonal_used": False,
        "fallback_reason": None,
    }

    use_seasonal = (
        seasonal_periods is not None
        and len(series) >= 2 * seasonal_periods  # require >=2 full cycles
    )

    try:
        if use_seasonal:
            model = ExponentialSmoothing(
                series, trend=trend, seasonal=seasonal, seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            )
            fit_info["seasonal_used"] = True
        else:
            model = ExponentialSmoothing(
                series, trend=trend, seasonal=None, initialization_method="estimated",
            )
            fit_info["fallback_reason"] = (
                f"insufficient history for a reliable seasonal fit: "
                f"{len(series)} days available, need >= {2 * (seasonal_periods or 0)} "
                f"(2 full cycles of {seasonal_periods} days)"
            )
        fitted = model.fit(optimized=True)
        forecast = fitted.forecast(len(test))
        predictions = pd.Series(forecast.values, index=test.index)
    except Exception as exc:  # statsmodels can raise on degenerate series
        logger.warning("Holt-Winters fit failed (%s); returning NaN forecast.", exc)
        fit_info["fallback_reason"] = f"fit failed: {exc}"
        predictions = pd.Series(np.nan, index=test.index)

    logger.info(
        "Holt-Winters: seasonal_used=%s, train_days=%s, cycles_available=%.2f",
        fit_info["seasonal_used"], fit_info["train_length_days"],
        fit_info["seasonal_cycles_available"] or 0.0,
    )
    return predictions, fit_info
