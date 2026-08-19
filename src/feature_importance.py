"""Feature importance: three independent techniques, compared rather than
trusted individually.

Each method answers a subtly different question:
- **XGBoost native importance** (gain-based): how much did splits on this
  feature reduce training loss, summed across all trees? Biased toward
  high-cardinality / frequently-split features and computed on TRAINING
  data structure, not held-out predictive value.
- **Permutation importance**: how much does held-out (validation) score
  degrade when this feature's values are shuffled? Model-agnostic, measured
  on data the model didn't train on -- closer to "how much does the model
  actually rely on this at prediction time."
- **SHAP**: per-prediction attribution based on cooperative game theory,
  averaged to a global importance. Captures interaction effects the other
  two can miss, at higher computational cost.

None of these establish causality -- see the explicit caveat printed by
compare_importance_methods and repeated in the notebook.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

logger = logging.getLogger(__name__)


def xgb_native_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Gain-based feature importance directly from the fitted XGBoost model.
    Fast (no extra computation), but reflects training-time split behavior,
    not held-out predictive contribution.
    """
    importances = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def compute_permutation_importance(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    scoring: str = "neg_mean_absolute_error",
) -> pd.DataFrame:
    """Permutation importance on held-out (X, y) -- should be validation or
    test data, NOT the training set, or this just re-measures overfitting.

    Returns mean and std of importance across n_repeats shuffles per
    feature, so the notebook can show whether a feature's importance is
    stable or noisy.
    """
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, scoring=scoring, n_jobs=-1,
    )
    df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def compute_shap_importance(
    model,
    X: pd.DataFrame,
    max_samples: int = 2000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Mean |SHAP value| per feature, using TreeExplainer (exact and fast
    for tree ensembles like XGBoost).

    Subsampled to max_samples rows for speed on large datasets -- SHAP's
    per-row cost adds up; a few thousand rows is enough for a stable global
    importance ranking without a multi-minute wait.
    """
    if len(X) > max_samples:
        X_sample = X.sample(max_samples, random_state=random_state)
    else:
        X_sample = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs_shap})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def compare_importance_methods(
    xgb_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    shap_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all three rankings into one table with a rank per method and
    the Spearman rank correlation between each pair, so agreement/disagreement
    between methods is explicit rather than eyeballed.

    IMPORTANT: none of these three methods establishes causality. High
    importance means the model relies on the feature to make accurate
    predictions -- it does not mean that feature CAUSES the target to
    change. Two correlated features (e.g. temperature and feels_like) can
    split importance between them arbitrarily depending on tree structure,
    which is a modeling artifact, not evidence about the physical world.
    """
    xgb_rank = xgb_df.assign(xgb_rank=range(1, len(xgb_df) + 1))[["feature", "xgb_rank", "importance"]]
    perm_rank = perm_df.assign(perm_rank=range(1, len(perm_df) + 1))[["feature", "perm_rank", "importance_mean"]]
    shap_rank = shap_df.assign(shap_rank=range(1, len(shap_df) + 1))[["feature", "shap_rank", "mean_abs_shap"]]

    merged = xgb_rank.merge(perm_rank, on="feature").merge(shap_rank, on="feature")
    merged = merged.rename(columns={
        "importance": "xgb_importance",
        "importance_mean": "perm_importance",
        "mean_abs_shap": "shap_importance",
    })

    spearman_xgb_perm = merged["xgb_rank"].corr(merged["perm_rank"], method="spearman")
    spearman_xgb_shap = merged["xgb_rank"].corr(merged["shap_rank"], method="spearman")
    spearman_perm_shap = merged["perm_rank"].corr(merged["shap_rank"], method="spearman")

    logger.info(
        "Rank correlations -- XGB vs Perm: %.3f | XGB vs SHAP: %.3f | Perm vs SHAP: %.3f",
        spearman_xgb_perm, spearman_xgb_shap, spearman_perm_shap,
    )
    merged.attrs["spearman_xgb_perm"] = spearman_xgb_perm
    merged.attrs["spearman_xgb_shap"] = spearman_xgb_shap
    merged.attrs["spearman_perm_shap"] = spearman_perm_shap

    return merged.sort_values("xgb_rank").reset_index(drop=True)
