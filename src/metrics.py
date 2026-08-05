"""Forecast accuracy metrics used across the pipeline.

These are the metrics demand planning teams actually act on, rather than
the academic defaults:

  - WMAPE (Weighted MAPE): error weighted by actual volume. More robust
    than plain MAPE, which is undefined/explosive on the many zero-sales
    days present at SKU x store granularity.
  - Bias: signed relative error. Positive means over-forecasting (excess
    inventory risk); negative means under-forecasting (stockout risk).
  - FVA (Forecast Value Added): how much a model improves on a naive
    baseline. Standard demand-planning KPI: a model that can't beat the
    naive baseline is adding cost, not value.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def wmape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Weighted Mean Absolute Percentage Error (0 = perfect)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(y_true - y_pred).sum() / denom)


def bias(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Signed relative error: (sum pred - sum actual) / sum actual."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = y_true.sum()
    if denom == 0:
        return float("nan")
    return float((y_pred.sum() - y_true.sum()) / y_true.sum())


def forecast_value_added(baseline_wmape: float, model_wmape: float) -> float:
    """FVA as the relative WMAPE reduction of the model over the baseline.

    Positive = the model beats the naive baseline; negative = it is worse
    and should not be deployed.
    """
    if baseline_wmape == 0:
        return float("nan")
    return float((baseline_wmape - model_wmape) / baseline_wmape)
