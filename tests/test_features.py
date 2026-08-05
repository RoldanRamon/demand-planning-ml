"""Tests for the feature engineering — the part most prone to silent
data leakage, which would inflate accuracy and never show up as an error.
"""
import numpy as np
import pandas as pd

from src.features import add_features, feature_columns


def _single_series(n_days=120):
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    return pd.DataFrame({
        "id": "ITEM_A",
        "item_id": "ITEM_A",
        "dept_id": "DEPT_A",
        "cat_id": "CAT_A",
        "date": dates,
        "sales": np.arange(n_days, dtype=float),  # strictly increasing -> easy to check
    })


def test_lag_uses_only_past_values():
    df = add_features(_single_series(), horizon=1).reset_index(drop=True)
    # lag_1 at row i must equal sales at row i-1 (never a future value)
    assert df.loc[10, "lag_1"] == df.loc[9, "sales"]
    assert df.loc[50, "lag_7"] == df.loc[43, "sales"]
    assert np.isnan(df.loc[0, "lag_1"])  # nothing before the first day


def test_rolling_features_do_not_see_the_current_day():
    df = add_features(_single_series(), horizon=1).reset_index(drop=True)
    # roll_mean_7 at row i averages sales[i-7 .. i-1], excluding day i itself
    expected = df.loc[13:19, "sales"].mean()  # rows 13..19 feed row 20
    assert np.isclose(df.loc[20, "roll_mean_7"], expected)


def test_operational_horizon_excludes_short_lags():
    # At a 28-day horizon, lags shorter than 28 are not knowable at the
    # origin and must be excluded to avoid leakage.
    cols = feature_columns(horizon=28)
    assert "lag_1" not in cols
    assert "lag_7" not in cols
    assert "lag_14" not in cols
    assert "lag_28" in cols


def test_optimistic_horizon_includes_all_lags():
    cols = feature_columns(horizon=1)
    for lag in [1, 7, 14, 28]:
        assert f"lag_{lag}" in cols


def test_horizon_rolling_is_shifted_by_horizon():
    # For horizon=28, roll_mean at row i must not use any day within 28
    # days before i (it is shifted by the horizon, not by 1).
    df = add_features(_single_series(), horizon=28).reset_index(drop=True)
    # sales are the row index, so the most recent value feeding row 60 must
    # be sales at row 60-28 = 32 or earlier.
    row = 60
    window_max_allowed = df.loc[row - 28, "sales"]
    assert df.loc[row, "roll_mean_7"] <= window_max_allowed
