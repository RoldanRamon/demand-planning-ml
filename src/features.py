"""Horizon-aware feature engineering.

The subtle-but-critical point for demand planning: a forecast made at an
origin `t0` for a horizon `H` predicts days `t0+1 .. t0+H`, and every
feature must be computable from data available **at t0**. A lag of `k` days
for day `t0+h` reads sales at `t0+h-k`; that value is known at t0 only when
`k >= h`. So for the whole window to be leak-free, a lag `k` is usable only
if `k >= H`, and rolling statistics must be shifted by `H`, not by 1.

`add_features(df, horizon=H)` builds exactly the leak-free feature set for
horizon `H`. `horizon=1` reproduces the optimistic "I know yesterday's
sales" setup; `horizon=28` reflects an operational 4-week demand plan.
"""
from __future__ import annotations

import pandas as pd

LAG_DAYS = [1, 7, 14, 28]
ROLL_WINDOWS = [7, 28]
STATIC_FEATURES = [
    "sell_price", "promo_flag", "snap_CA", "dow", "day_of_year",
    "item_code", "dept_code", "cat_code",
]


def add_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Add leak-free features for the given forecast horizon (days)."""
    df = df.sort_values(["id", "date"]).copy()
    g = df.groupby("id")["sales"]

    for lag in LAG_DAYS:
        if lag >= horizon:
            df[f"lag_{lag}"] = g.shift(lag)

    for w in ROLL_WINDOWS:
        shifted = g.shift(horizon)
        df[f"roll_mean_{w}"] = shifted.rolling(w).mean().reset_index(level=0, drop=True)
        df[f"roll_std_{w}"] = shifted.rolling(w).std().reset_index(level=0, drop=True)

    df["dow"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["item_code"] = df["item_id"].astype("category").cat.codes
    df["dept_code"] = df["dept_id"].astype("category").cat.codes
    df["cat_code"] = df["cat_id"].astype("category").cat.codes

    return df


def feature_columns(horizon: int = 1) -> list[str]:
    """The feature columns available (leak-free) at the given horizon."""
    lags = [f"lag_{lag}" for lag in LAG_DAYS if lag >= horizon]
    rolls = [f"roll_mean_{w}" for w in ROLL_WINDOWS] + [f"roll_std_{w}" for w in ROLL_WINDOWS]
    return lags + rolls + STATIC_FEATURES
