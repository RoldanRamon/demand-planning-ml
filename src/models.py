"""Forecasting models: a naive seasonal baseline and the ML model.

Model choice — `HistGradientBoostingRegressor` (scikit-learn):
  - **Histogram-based gradient boosting** — the technique LightGBM
    popularized — so it trains in seconds, which is what makes rolling
    multi-window backtesting practical without a heavy native dependency.
  - **Poisson loss** for the point forecast: demand is non-negative count
    data, and Poisson is the appropriate likelihood — a domain-fit choice
    over plain squared-error regression.
  - **Quantile loss** for prediction intervals: inventory / safety-stock
    decisions need the distribution, not just the mean, so the model also
    predicts the 10th and 90th percentiles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config


def naive_seasonal_forecast(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Baseline: average of the last 4 occurrences of the same weekday.

    Uses only pre-origin history, so it is horizon-agnostic (fair to
    compare against any horizon of the ML model).
    """
    hist = train.copy()
    hist["dow"] = hist["date"].dt.dayofweek
    ref = (
        hist.groupby(["id", "dow"])["sales"]
        .apply(lambda s: s.tail(4).mean())
        .reset_index()
        .rename(columns={"sales": "sales_pred"})
    )
    t = test.copy()
    t["dow"] = t["date"].dt.dayofweek
    t = t.merge(ref, on=["id", "dow"], how="left")
    t["sales_pred"] = t["sales_pred"].fillna(hist["sales"].mean())
    return t["sales_pred"].to_numpy()


def train_point_model(X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingRegressor:
    """Fit the Poisson point-forecast model."""
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        max_iter=300,
        max_depth=4,
        random_state=config.RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def train_quantile_model(
    X: pd.DataFrame, y: pd.Series, quantile: float,
) -> HistGradientBoostingRegressor:
    """Fit a quantile model for one tail of the prediction interval."""
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        learning_rate=0.05,
        max_iter=200,
        max_depth=4,
        random_state=config.RANDOM_STATE,
    )
    model.fit(X, y)
    return model
