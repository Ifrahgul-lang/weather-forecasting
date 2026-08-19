"""Forecast evaluation: MAE, RMSE, MAPE, and a comparison table builder.

No single metric is trusted alone (per the assessment brief) -- MAE and RMSE
are always reported together (RMSE penalizes large errors more, so a gap
between the two indicates the model is occasionally very wrong even if
"usually fine"), and MAPE is reported with an explicit note about its
known failure mode (blows up / is undefined near zero actuals -- relevant
here for precip_mm, less so for temperature_celsius which rarely nears 0
in absolute terms but does cross it, hence still worth flagging).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    valid = y_true.notna() & y_pred.notna()
    if not valid.any():
        return np.nan
    return float(np.mean(np.abs(y_true[valid] - y_pred[valid])))


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    valid = y_true.notna() & y_pred.notna()
    if not valid.any():
        return np.nan
    return float(np.sqrt(np.mean((y_true[valid] - y_pred[valid]) ** 2)))


def mape(y_true: pd.Series, y_pred: pd.Series, zero_threshold: float = 1.0) -> float | None:
    """Mean Absolute Percentage Error, restricted to |y_true| >= zero_threshold.

    Returns None (not NaN) when too few points qualify, signaling "not a
    meaningful metric here" distinctly from "computed and came out to NaN".
    Default zero_threshold=1.0 is tuned for temperature in Celsius, where
    values near 0 are common (freezing point) and would make raw MAPE
    explode/be undefined -- not because the model is bad, but because
    percentage error near zero is not a meaningful concept.
    """
    valid = y_true.notna() & y_pred.notna() & (y_true.abs() >= zero_threshold)
    if valid.sum() < max(5, 0.1 * len(y_true)):
        return None
    return float(np.mean(np.abs((y_true[valid] - y_pred[valid]) / y_true[valid])) * 100)


def evaluate_forecast(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str,
    train_time_s: float | None = None,
    predict_time_s: float | None = None,
) -> dict:
    """Single-row metrics dict, ready to append into a comparison table."""
    return {
        "Model": model_name,
        "MAE": round(mae(y_true, y_pred), 3),
        "RMSE": round(rmse(y_true, y_pred), 3),
        "MAPE": (lambda m: round(m, 2) if m is not None else None)(mape(y_true, y_pred)),
        "Training Time (s)": round(train_time_s, 3) if train_time_s is not None else None,
        "Prediction Time (s)": round(predict_time_s, 4) if predict_time_s is not None else None,
        "N Evaluated": int((y_true.notna() & y_pred.notna()).sum()),
    }


def build_comparison_table(rows: list[dict]) -> pd.DataFrame:
    """Assemble a list of evaluate_forecast() dicts into the standard
    Model | MAE | RMSE | MAPE | Training Time | Prediction Time table.
    """
    df = pd.DataFrame(rows)
    return df.sort_values("MAE").reset_index(drop=True)
