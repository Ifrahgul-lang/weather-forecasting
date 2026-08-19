"""Ensemble forecasting: weighted averaging with weights optimized on the
VALIDATION set, never the test set.

Only one technique is implemented deliberately: a convex combination
(weights >= 0, sum to 1) found by minimizing a chosen metric on validation
predictions via constrained optimization. This is "weighted averaging" per
the assessment brief, and is a restricted form of stacking (a linear
meta-learner with a simplex constraint instead of an unconstrained fit) --
the constraint keeps the result interpretable ("70% pooled XGBoost, 30%
Holt-Winters") and prevents the optimizer from extrapolating wildly outside
the range of its inputs, which an unconstrained linear stack can do on a
small validation set.

The brief is explicit that an ensemble should only be used if it genuinely
helps -- this module reports the optimized weights and the validation
metric achieved, but the DECISION to keep or discard the ensemble is made
downstream by comparing test-set performance against the best individual
model, not by this module.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


def optimize_ensemble_weights(
    val_actual: pd.Series,
    val_preds: dict[str, pd.Series],
    metric_fn,
) -> dict[str, float]:
    """Find the convex-combination weights that minimize metric_fn on
    VALIDATION predictions.

    metric_fn must have signature (y_true: pd.Series, y_pred: pd.Series) -> float
    (e.g. src.evaluation.mae). Rows where any input is NaN are dropped
    before optimizing, and the achieved metric is on this same clean subset.

    Returns a dict {model_name: weight}, weights >= 0, summing to 1.
    """
    names = list(val_preds.keys())
    X = np.column_stack([val_preds[n].to_numpy() for n in names])
    y = val_actual.to_numpy()

    valid = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    X_valid, y_valid = X[valid], y[valid]

    if len(y_valid) == 0:
        logger.warning("No valid overlapping rows to optimize ensemble weights; falling back to equal weights.")
        return {n: 1.0 / len(names) for n in names}

    def objective(w: np.ndarray) -> float:
        blended = X_valid @ w
        return metric_fn(pd.Series(y_valid), pd.Series(blended))

    n_models = len(names)
    w0 = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0)] * n_models
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        logger.warning("Weight optimization did not converge (%s); falling back to equal weights.", result.message)
        weights = {n: 1.0 / n_models for n in names}
    else:
        # Clip tiny numerical noise (e.g. -1e-12) and renormalize to sum exactly to 1.
        w = np.clip(result.x, 0.0, 1.0)
        w = w / w.sum()
        weights = dict(zip(names, w))

    logger.info("Optimized ensemble weights: %s", {k: round(v, 3) for k, v in weights.items()})
    return weights


def apply_ensemble_weights(preds: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    """Blend predictions using the given weights (as returned by
    optimize_ensemble_weights). All series must share the same index.
    """
    combined = None
    for name, w in weights.items():
        term = preds[name] * w
        combined = term if combined is None else combined + term
    return combined
