"""Rolling-origin backtesting.

A single holdout tells you the accuracy on one slice of time — which can be
lucky or unlucky. Rolling-origin evaluation retrains the model at several
successive cut-offs and measures accuracy on each subsequent window, so we
can see whether the model's edge over the baseline is stable or a fluke.
This is the time-series-correct analogue of cross-validation: training data
always precedes the window it is scored on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import feature_columns
from .metrics import bias, forecast_value_added, wmape
from .models import naive_seasonal_forecast, train_point_model


def rolling_origin_backtest(df_feat: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Retrain at N successive origins; score each subsequent window.

    Windows are consecutive and non-overlapping, ending at the latest date;
    each model trains only on data strictly before its window.
    """
    cols = feature_columns(horizon)
    max_date = df_feat["date"].max()
    rows = []

    for w in range(config.N_BACKTEST_WINDOWS):
        win_end = max_date - pd.Timedelta(days=w * config.TEST_DAYS)
        win_start = win_end - pd.Timedelta(days=config.TEST_DAYS)

        train = df_feat[df_feat["date"] <= win_start].dropna(subset=cols)
        test = df_feat[(df_feat["date"] > win_start) & (df_feat["date"] <= win_end)]
        test = test.dropna(subset=cols).copy()
        if train.empty or test.empty:
            continue

        model = train_point_model(train[cols], train["sales"])
        test["pred_ml"] = np.clip(model.predict(test[cols]), 0, None)
        test["pred_naive"] = naive_seasonal_forecast(
            df_feat[df_feat["date"] <= win_start], test[["id", "date"]]
        )

        y = test["sales"].to_numpy()
        w_naive = wmape(y, test["pred_naive"].to_numpy())
        w_ml = wmape(y, test["pred_ml"].to_numpy())
        rows.append({
            "window": config.N_BACKTEST_WINDOWS - w,
            "window_end": win_end.date().isoformat(),
            "wmape_naive": w_naive * 100,
            "wmape_ml": w_ml * 100,
            "bias_naive": bias(y, test["pred_naive"].to_numpy()) * 100,
            "bias_ml": bias(y, test["pred_ml"].to_numpy()) * 100,
            "fva_pct": forecast_value_added(w_naive, w_ml) * 100,
        })

    return pd.DataFrame(rows).sort_values("window").reset_index(drop=True)
