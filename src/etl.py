"""ETL: load the raw M5 files and reshape them into a modeling table.

Source: M5 Forecasting - Accuracy (Kaggle / Walmart). Three raw files are
reshaped and merged into one row per item-store-day, plus exploratory
aggregates computed on the full history before any train/test split.
"""
from __future__ import annotations

import pandas as pd

from . import config


def load_long_format() -> pd.DataFrame:
    """Reshape the wide M5 sales table to long and merge calendar + prices."""
    sales = pd.read_csv(config.DATA_DIR / "sales_train_validation.csv")
    sales = sales[sales["store_id"] == config.STORE_ID]

    sampled_ids = (
        sales.groupby("cat_id")["id"]
        .apply(lambda s: s.sample(min(config.N_ITEMS_PER_CAT, len(s)),
                                  random_state=config.RANDOM_STATE))
        .tolist()
    )
    sales = sales[sales["id"].isin(sampled_ids)]

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(id_vars=id_cols, value_vars=d_cols,
                      var_name="d", value_name="sales")

    calendar = pd.read_csv(config.DATA_DIR / "calendar.csv")[
        ["d", "date", "wm_yr_wk", "wday", "month", "year",
         "event_name_1", "snap_CA"]
    ]
    calendar["date"] = pd.to_datetime(calendar["date"])
    long = long.merge(calendar, on="d", how="left")

    prices = pd.read_csv(config.DATA_DIR / "sell_prices.csv")
    prices = prices[prices["store_id"] == config.STORE_ID]
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    long["promo_flag"] = long["event_name_1"].notna().astype(int)
    long["sell_price"] = long["sell_price"].ffill()
    return long.sort_values(["id", "date"]).reset_index(drop=True)


def compute_eda_artifacts(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Full-period exploratory aggregates, computed before any split."""
    daily_category = (
        df.groupby(["cat_id", "date"])["sales"].sum().reset_index(name="total_sales")
    )

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow = df["date"].dt.dayofweek
    dow_seasonality = (
        df.assign(dow=dow).groupby("dow")["sales"].mean().reset_index(name="avg_sales")
    )
    dow_seasonality["dow_name"] = dow_seasonality["dow"].map(dict(enumerate(dow_names)))

    promo_effect = (
        df.groupby(["cat_id", "promo_flag"])["sales"].mean().reset_index(name="avg_sales")
    )

    summary = pd.DataFrame([{
        "n_series": df["id"].nunique(),
        "n_days": df["date"].nunique(),
        "date_min": df["date"].min().date().isoformat(),
        "date_max": df["date"].max().date().isoformat(),
        "pct_zero_sales_days": float((df["sales"] == 0).mean() * 100),
        "mean_daily_sales": float(df["sales"].mean()),
        "std_daily_sales": float(df["sales"].std()),
        "mean_sell_price": float(df["sell_price"].mean()),
    }])

    return daily_category, dow_seasonality, promo_effect, summary
