"""Orchestration: run the full pipeline and write every result artifact.

Produces the CSVs the Streamlit dashboard reads. Run with:

    uv run python -m src.pipeline
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config, etl
from .backtest import rolling_origin_backtest
from .features import add_features, feature_columns
from .metrics import bias, forecast_value_added, wmape
from .models import naive_seasonal_forecast, train_point_model, train_quantile_model


def _split(df_feat: pd.DataFrame, cols: list[str]):
    cutoff = df_feat["date"].max() - pd.Timedelta(days=config.TEST_DAYS)
    train = df_feat[df_feat["date"] <= cutoff].dropna(subset=cols).copy()
    test = df_feat[df_feat["date"] > cutoff].dropna(subset=cols).copy()
    return train, test, cutoff


def run() -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    print(f"Loading M5 data (store={config.STORE_ID}, "
          f"~{config.N_ITEMS_PER_CAT} items/category)...")
    raw = etl.load_long_format()
    print(f"{raw['id'].nunique()} series, {len(raw):,} rows")

    # --- EDA (full history, before any split) ---------------------------
    daily_category, dow_seasonality, promo_effect, summary = etl.compute_eda_artifacts(raw)
    daily_category.to_csv(config.RESULTS_DIR / "eda_daily_category.csv", index=False)
    dow_seasonality.to_csv(config.RESULTS_DIR / "eda_dow_seasonality.csv", index=False)
    promo_effect.to_csv(config.RESULTS_DIR / "eda_promo_effect.csv", index=False)
    summary.to_csv(config.RESULTS_DIR / "eda_summary.csv", index=False)
    mean_price = float(summary.iloc[0]["mean_sell_price"])

    # --- Operational forecast (horizon = 28 days) -----------------------
    H = config.FORECAST_HORIZON
    print(f"Training operational model (horizon={H}d, Poisson HistGBR)...")
    df_h = add_features(raw, horizon=H)
    cols_h = feature_columns(H)
    train, test, _ = _split(df_h, cols_h)

    point = train_point_model(train[cols_h], train["sales"])
    test["pred_ml"] = np.clip(point.predict(test[cols_h]), 0, None)
    test["pred_naive"] = naive_seasonal_forecast(
        df_h[df_h["date"] <= test["date"].min() - pd.Timedelta(days=1)],
        test[["id", "date"]],
    )

    print("Training quantile models for prediction intervals...")
    q_low = train_quantile_model(train[cols_h], train["sales"], config.QUANTILE_LOW)
    q_high = train_quantile_model(train[cols_h], train["sales"], config.QUANTILE_HIGH)
    test["pred_lower"] = np.clip(q_low.predict(test[cols_h]), 0, None)
    test["pred_upper"] = np.clip(q_high.predict(test[cols_h]), 0, None)
    # guard: upper must not fall below lower
    test["pred_upper"] = np.maximum(test["pred_upper"], test["pred_lower"])

    test.to_csv(config.RESULTS_DIR / "m5_forecast_results.csv", index=False)

    agg = (
        test.groupby(["cat_id", "date"])[["sales", "pred_naive", "pred_ml"]]
        .sum().reset_index()
    )
    agg.to_csv(config.RESULTS_DIR / "m5_forecast_results_category.csv", index=False)

    # --- Feature importance (permutation, on a subsample) ---------------
    print("Computing permutation importance...")
    sample = test.sample(min(4000, len(test)), random_state=config.RANDOM_STATE)
    perm = permutation_importance(
        point, sample[cols_h], sample["sales"],
        n_repeats=5, random_state=config.RANDOM_STATE, scoring="neg_mean_absolute_error",
    )
    pd.DataFrame({
        "feature": cols_h,
        "importance": perm.importances_mean,
    }).sort_values("importance", ascending=False).to_csv(
        config.RESULTS_DIR / "feature_importance.csv", index=False)

    # --- Prediction-interval coverage -----------------------------------
    inside = ((test["sales"] >= test["pred_lower"]) & (test["sales"] <= test["pred_upper"]))
    pd.DataFrame([{
        "nominal_coverage": config.INTERVAL_NOMINAL_COVERAGE * 100,
        "empirical_coverage": float(inside.mean()) * 100,
        "mean_interval_width": float((test["pred_upper"] - test["pred_lower"]).mean()),
    }]).to_csv(config.RESULTS_DIR / "interval_coverage.csv", index=False)

    # --- FVA by category ------------------------------------------------
    fva_rows = []
    for cat, g in test.groupby("cat_id"):
        w_naive = wmape(g["sales"], g["pred_naive"])
        w_ml = wmape(g["sales"], g["pred_ml"])
        fva_rows.append({
            "cat_id": cat,
            "wmape_naive": w_naive * 100,
            "wmape_ml": w_ml * 100,
            "fva_pct": forecast_value_added(w_naive, w_ml) * 100,
        })
    pd.DataFrame(fva_rows).to_csv(config.RESULTS_DIR / "fva_by_category.csv", index=False)

    # --- Money impact ---------------------------------------------------
    total_actual = float(test["sales"].sum())
    naive_gap_units = total_actual - float(test["pred_naive"].sum())  # under-provisioned units
    ml_gap_units = total_actual - float(test["pred_ml"].sum())
    pd.DataFrame([{
        "mean_sell_price": mean_price,
        "naive_gap_units": naive_gap_units,
        "ml_gap_units": ml_gap_units,
        "naive_gap_value": naive_gap_units * mean_price,
        "ml_gap_value": ml_gap_units * mean_price,
        "avoided_value": (naive_gap_units - ml_gap_units) * mean_price,
        "window_days": config.TEST_DAYS,
    }]).to_csv(config.RESULTS_DIR / "money_impact.csv", index=False)

    # --- Horizon comparison: optimistic D+1 vs operational H ------------
    print("Comparing forecast horizons (D+1 vs operational)...")
    horizon_rows = []
    for h, label in [(1, "D+1 (optimistic)"), (H, f"D+{H} (operational)")]:
        dfx = add_features(raw, horizon=h)
        colsx = feature_columns(h)
        trx, tex, _ = _split(dfx, colsx)
        mx = train_point_model(trx[colsx], trx["sales"])
        pred = np.clip(mx.predict(tex[colsx]), 0, None)
        horizon_rows.append({
            "horizon": label,
            "horizon_days": h,
            "n_features": len(colsx),
            "wmape": wmape(tex["sales"], pred) * 100,
            "bias": bias(tex["sales"], pred) * 100,
        })
    pd.DataFrame(horizon_rows).to_csv(
        config.RESULTS_DIR / "horizon_comparison.csv", index=False)

    # --- Rolling-origin backtest ----------------------------------------
    print(f"Rolling-origin backtest ({config.N_BACKTEST_WINDOWS} windows)...")
    backtest = rolling_origin_backtest(df_h, horizon=H)
    backtest.to_csv(config.RESULTS_DIR / "backtest_windows.csv", index=False)

    # --- Headline summary ----------------------------------------------
    y = test["sales"]
    y_agg = agg["sales"]
    pd.DataFrame([{
        "wmape_naive_granular": wmape(y, test["pred_naive"]) * 100,
        "wmape_ml_granular": wmape(y, test["pred_ml"]) * 100,
        "bias_naive_granular": bias(y, test["pred_naive"]) * 100,
        "bias_ml_granular": bias(y, test["pred_ml"]) * 100,
        "wmape_naive_category": wmape(y_agg, agg["pred_naive"]) * 100,
        "wmape_ml_category": wmape(y_agg, agg["pred_ml"]) * 100,
        "fva_overall": forecast_value_added(
            wmape(y, test["pred_naive"]), wmape(y, test["pred_ml"])) * 100,
        "backtest_fva_mean": float(backtest["fva_pct"].mean()),
        "backtest_fva_std": float(backtest["fva_pct"].std()),
        "horizon_days": H,
    }]).to_csv(config.RESULTS_DIR / "metrics_summary.csv", index=False)

    print(f"\nAll artifacts written to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    run()
