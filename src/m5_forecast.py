"""
Demand forecasting pipeline on the real M5 Forecasting - Accuracy dataset
(Walmart / Kaggle): statistical baseline vs. Machine Learning.

Scope: one store (STORE_ID) and a sample of N_ITEMS_PER_CAT items per
category, to keep training fast without relying on lightgbm/GPU. The goal
is to demonstrate the method (baseline vs. ML, WMAPE/Bias, hierarchical
rollup), not to run the full competition (30k series).

Business metrics:
  - WMAPE (Weighted MAPE): error weighted by actual volume, more robust
    than plain MAPE when there are low/zero-sales days.
  - Bias: (sum predicted - sum actual) / sum actual -> over-forecasting
    (bias > 0) or under-forecasting (bias < 0), which translates directly
    into excess inventory or stockout risk.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

STORE_ID = "CA_1"
N_ITEMS_PER_CAT = 60  # sample per category, keeps the dataset lightweight
TEST_DAYS = 56  # ~8-week holdout


def wmape(y_true, y_pred):
    return np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()


def bias(y_true, y_pred):
    return (y_pred.sum() - y_true.sum()) / y_true.sum()


def load_long_format():
    sales = pd.read_csv(DATA_DIR / "sales_train_validation.csv")
    sales = sales[sales["store_id"] == STORE_ID]

    sampled_ids = (
        sales.groupby("cat_id")["id"]
        .apply(lambda s: s.sample(min(N_ITEMS_PER_CAT, len(s)), random_state=42))
        .tolist()
    )
    sales = sales[sales["id"].isin(sampled_ids)]

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(id_vars=id_cols, value_vars=d_cols, var_name="d", value_name="sales")

    calendar = pd.read_csv(DATA_DIR / "calendar.csv")[
        ["d", "date", "wm_yr_wk", "wday", "month", "year",
         "event_name_1", "snap_CA"]
    ]
    calendar["date"] = pd.to_datetime(calendar["date"])
    long = long.merge(calendar, on="d", how="left")

    prices = pd.read_csv(DATA_DIR / "sell_prices.csv")
    prices = prices[prices["store_id"] == STORE_ID]
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    long["promo_flag"] = long["event_name_1"].notna().astype(int)
    long["sell_price"] = long["sell_price"].ffill()
    return long.sort_values(["id", "date"]).reset_index(drop=True)


def add_features(df):
    df = df.sort_values(["id", "date"]).copy()
    g = df.groupby("id")["sales"]

    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = g.shift(lag)

    df["roll_mean_7"] = g.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    df["roll_mean_28"] = g.shift(1).rolling(28).mean().reset_index(level=0, drop=True)
    df["roll_std_7"] = g.shift(1).rolling(7).std().reset_index(level=0, drop=True)

    df["dow"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    df["item_code"] = df["item_id"].astype("category").cat.codes
    df["dept_code"] = df["dept_id"].astype("category").cat.codes
    df["cat_code"] = df["cat_id"].astype("category").cat.codes

    return df


def naive_seasonal_forecast(train, test):
    """Baseline: average of the last 4 occurrences of the same weekday."""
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


def compute_eda_artifacts(df):
    """Full-period exploratory aggregates, computed before any train/test split."""
    daily_category = (
        df.groupby(["cat_id", "date"])["sales"].sum().reset_index(name="total_sales")
    )

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_seasonality = df.groupby("dow")["sales"].mean().reset_index(name="avg_sales")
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
    }])

    return daily_category, dow_seasonality, promo_effect, summary


def run():
    print(f"Loading M5 data (store={STORE_ID}, ~{N_ITEMS_PER_CAT} items/category)...")
    df = load_long_format()
    df = add_features(df)
    print(f"{df['id'].nunique()} series, {len(df):,} rows")

    RESULTS_DIR.mkdir(exist_ok=True)
    daily_category, dow_seasonality, promo_effect, summary = compute_eda_artifacts(df)
    daily_category.to_csv(RESULTS_DIR / "eda_daily_category.csv", index=False)
    dow_seasonality.to_csv(RESULTS_DIR / "eda_dow_seasonality.csv", index=False)
    promo_effect.to_csv(RESULTS_DIR / "eda_promo_effect.csv", index=False)
    summary.to_csv(RESULTS_DIR / "eda_summary.csv", index=False)

    cutoff = df["date"].max() - pd.Timedelta(days=TEST_DAYS)
    train = df[df["date"] <= cutoff].dropna(subset=["lag_28"]).copy()
    test = df[df["date"] > cutoff].copy()

    feature_cols = [
        "lag_1", "lag_7", "lag_14", "lag_28",
        "roll_mean_7", "roll_mean_28", "roll_std_7",
        "sell_price", "promo_flag", "snap_CA", "dow", "day_of_year",
        "item_code", "dept_code", "cat_code",
    ]
    test_feat = test.dropna(subset=feature_cols).copy()

    print("Training GradientBoostingRegressor...")
    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42,
    )
    model.fit(train[feature_cols], train["sales"])
    test_feat["pred_ml"] = np.clip(model.predict(test_feat[feature_cols]), 0, None)

    feature_importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    feature_importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    test_feat["pred_naive"] = naive_seasonal_forecast(
        df[df["date"] <= cutoff], test_feat[["id", "date"]]
    )

    y_true = test_feat["sales"].to_numpy()
    print("\n=== Item x Store level (granular) ===")
    for name, col in [("Naive seasonal", "pred_naive"), ("ML (GradientBoosting)", "pred_ml")]:
        y_pred = test_feat[col].to_numpy()
        print(f"{name:22s}  WMAPE={wmape(y_true, y_pred)*100:5.1f}%   Bias={bias(y_true, y_pred)*100:+5.1f}%")

    agg = test_feat.groupby(["cat_id", "date"])[["sales", "pred_naive", "pred_ml"]].sum().reset_index()
    print("\n=== Category level (aggregated - rollup) ===")
    for name, col in [("Naive seasonal", "pred_naive"), ("ML (GradientBoosting)", "pred_ml")]:
        y_true_agg = agg["sales"].to_numpy()
        y_pred_agg = agg[col].to_numpy()
        print(f"{name:22s}  WMAPE={wmape(y_true_agg, y_pred_agg)*100:5.1f}%   Bias={bias(y_true_agg, y_pred_agg)*100:+5.1f}%")

    print("\n=== ML WMAPE by category (granular) ===")
    for cat, g in test_feat.groupby("cat_id"):
        print(f"{cat:12s}  WMAPE={wmape(g['sales'].to_numpy(), g['pred_ml'].to_numpy())*100:5.1f}%")

    test_feat.to_csv(RESULTS_DIR / "m5_forecast_results.csv", index=False)
    agg.to_csv(RESULTS_DIR / "m5_forecast_results_category.csv", index=False)
    print(f"\nResults saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    run()
