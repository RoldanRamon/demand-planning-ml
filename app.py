"""
Streamlit dashboard for the demand forecasting results (M5 / Walmart).

Structured as a short narrative rather than a grid of loose charts: each
section in the sidebar makes one point (baseline vs. ML, why bias matters,
why aggregation level matters, where the model struggles), with the chart
as evidence for that point rather than the whole story.

Reads the CSVs produced by `src/m5_forecast.py` (results/).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Palette slots (see dataviz reference).
COLOR_ACTUAL = "#0b0b0b"
COLOR_NAIVE = "#eb6834"
COLOR_ML = "#2a78d6"
COLOR_MUTED = "#898781"
SURFACE = "#fcfcfb"
GRID = "#e1e0d9"


def wmape(y_true, y_pred):
    return (y_true - y_pred).abs().sum() / y_true.abs().sum()


def bias(y_true, y_pred):
    return (y_pred.sum() - y_true.sum()) / y_true.sum()


@st.cache_data
def load_data():
    granular = pd.read_csv(RESULTS_DIR / "m5_forecast_results.csv", parse_dates=["date"])
    category = pd.read_csv(RESULTS_DIR / "m5_forecast_results_category.csv", parse_dates=["date"])
    daily_category = pd.read_csv(RESULTS_DIR / "eda_daily_category.csv", parse_dates=["date"])
    dow_seasonality = pd.read_csv(RESULTS_DIR / "eda_dow_seasonality.csv")
    promo_effect = pd.read_csv(RESULTS_DIR / "eda_promo_effect.csv")
    eda_summary = pd.read_csv(RESULTS_DIR / "eda_summary.csv")
    feature_importance = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    return granular, category, daily_category, dow_seasonality, promo_effect, eda_summary, feature_importance


INK = "#0b0b0b"
MUTED_INK = "#52514e"


def base_layout(fig, height=380, has_legend=True, **kwargs):
    title = kwargs.pop("title", None)
    if title is not None:
        kwargs["title"] = {"text": title, "font": {"color": INK}}
    bottom_margin = 55 if has_legend else 10
    fig.update_layout(
        height=height,
        margin={"t": 45, "l": 10, "r": 10, "b": bottom_margin},
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        font={"color": INK},
        legend={
            "orientation": "h", "yanchor": "top", "y": -0.15, "xanchor": "left", "x": 0,
            "font": {"color": INK}, "bgcolor": "rgba(0,0,0,0)",
        } if has_legend else {},
        xaxis={"gridcolor": GRID, "zeroline": False, "color": MUTED_INK,
               "tickfont": {"color": MUTED_INK}, "title": {"font": {"color": MUTED_INK}},
               "linecolor": GRID},
        yaxis={"gridcolor": GRID, "zeroline": False, "color": MUTED_INK,
               "tickfont": {"color": MUTED_INK}, "title": {"font": {"color": MUTED_INK}},
               "linecolor": GRID},
        **kwargs,
    )
    return fig


st.set_page_config(page_title="Demand Planning — M5 Forecast", layout="wide", initial_sidebar_state="expanded")
granular, category, daily_category, dow_seasonality, promo_effect, eda_summary, feature_importance = load_data()

g_wmape_naive = wmape(granular["sales"], granular["pred_naive"])
g_wmape_ml = wmape(granular["sales"], granular["pred_ml"])
g_bias_naive = bias(granular["sales"], granular["pred_naive"])
g_bias_ml = bias(granular["sales"], granular["pred_ml"])
c_wmape_naive = wmape(category["sales"], category["pred_naive"])
c_wmape_ml = wmape(category["sales"], category["pred_ml"])

# --- Sidebar navigation --------------------------------------------------
st.sidebar.title("Demand Planning")
st.sidebar.caption("M5 (Walmart) forecast case study")
section = st.sidebar.radio(
    "Story",
    [
        "1. The problem",
        "2. Data & ETL",
        "3. Does ML help?",
        "4. Why Bias, not just error",
        "5. The rollup effect",
        "6. Where the model struggles",
        "7. Model diagnostics",
        "8. Explore an item",
        "Technology & Methodology",
    ],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption(
    "Store CA_1, 180 series (60 items × 3 categories), 8-week holdout. "
    "Baseline: naive seasonal. Model: GradientBoostingRegressor."
)

# ==========================================================================
if section == "1. The problem":
    st.title("Can machine learning improve demand forecasts?")
    st.markdown(
        """
Every demand plan is a bet: forecast too high and you tie up cash in excess
inventory; forecast too low and you stock out. Retail and CPG supply chains
run on this trade-off every week, for every SKU, at every location.

This project tests a simple question on **real retail data** (the M5 /
Walmart dataset, 180 item-store series): does a Machine Learning model
actually beat the kind of simple seasonal average a planner might use as a
first pass — and where does it help most?

Use the sections on the left to walk through the analysis — data source,
exploration, results, and model diagnostics — or jump straight to
**"8. Explore an item"** to see individual forecasts.
        """
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("WMAPE — ML (granular)", f"{g_wmape_ml*100:.1f}%")
    col2.metric("Bias — ML (granular)", f"{g_bias_ml*100:+.1f}%")
    col3.metric("WMAPE — ML (category rollup)", f"{c_wmape_ml*100:.1f}%")

# ==========================================================================
elif section == "2. Data & ETL":
    st.title("Where the data comes from, and what we do to it")
    st.markdown(
        """
This project deliberately uses **real retail data**, not a synthetic
dataset, so the noise, intermittency and scale are the genuine article.

**Source:** [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition dataset, hosted on **Kaggle**, built from ~5 years of real
Walmart sales across 10 stores, 3 US states and 3,049 products. It is the
most widely used public benchmark in the demand forecasting field (used in
academic papers and by practitioners) — chosen here over a synthetic
dataset specifically so the results reflect real purchasing patterns,
not an idealized signal.

This app works on a **sample**: store `CA_1`, 60 items per category
(180 series), to keep the pipeline fast to iterate on. The same code
generalizes to the full 30,490-series dataset.
        """
    )

    st.markdown("#### Raw files")
    files_df = pd.DataFrame([
        {"file": "sales_train_validation.csv", "grain": "1 row per item × store", "content": "daily unit sales, wide format (one column per day)"},
        {"file": "calendar.csv", "grain": "1 row per day", "content": "date, weekday, month, events/holidays, SNAP (food-assistance) flags"},
        {"file": "sell_prices.csv", "grain": "1 row per item × store × week", "content": "weekly selling price"},
    ])
    st.table(files_df.set_index("file"))

    st.markdown("#### ETL steps")
    st.markdown(
        """
1. **Reshape** `sales_train_validation.csv` from wide (one column per day)
   to long (one row per item-store-day) with `pandas.melt`.
2. **Merge** in `calendar.csv` (date, weekday, SNAP/promo signal) and
   `sell_prices.csv` (weekly price) on their respective keys.
3. **Feature engineering**: lag features (1/7/14/28 days), rolling
   mean/std (7/28 days), calendar features (day-of-week, day-of-year),
   and categorical codes for item/department/category.
4. **Time-based split**: train on the past, hold out the last 8 weeks —
   never a random split, since a forecast model is only ever asked to
   predict the future in production.
        """
    )

    s = eda_summary.iloc[0]
    st.markdown("#### A first look at the data (before any modeling)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Days covered", f"{int(s['n_days'])}")
    c2.metric("Series in sample", f"{int(s['n_series'])}")
    c3.metric("Zero-sales days", f"{s['pct_zero_sales_days']:.1f}%")
    c4.metric("Mean daily units (per series)", f"{s['mean_daily_sales']:.1f}")

    fig = go.Figure()
    for i, (cat, g) in enumerate(daily_category.groupby("cat_id")):
        color = [COLOR_ML, COLOR_NAIVE, "#4a3aa7"][i % 3]
        fig.add_trace(go.Scatter(x=g["date"], y=g["total_sales"], name=cat, mode="lines", line={"color": color, "width": 1.5}))
    base_layout(fig, height=380, title="Total daily sales by category (full 2011–2016 history, sampled series)", yaxis_title="Units sold")
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(
        f"{s['pct_zero_sales_days']:.1f}% of item-store-days have zero sales — typical of retail at "
        "SKU × store granularity, and the reason WMAPE (not plain MAPE, which breaks at zero) is used throughout."
    )

    left, right = st.columns(2)
    with left:
        dow_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_plot = dow_seasonality.set_index("dow_name").reindex(dow_order).reset_index()
        fig_dow = go.Figure(go.Bar(x=dow_plot["dow_name"], y=dow_plot["avg_sales"], marker_color=COLOR_ML))
        base_layout(fig_dow, title="Weekly seasonality (avg. sales by weekday)", yaxis_title="Avg. units", height=320)
        st.plotly_chart(fig_dow, width="stretch", theme=None)
    with right:
        promo_plot = promo_effect.copy()
        promo_plot["promo_label"] = promo_plot["promo_flag"].map({0: "No event", 1: "Event day"})
        fig_promo = go.Figure()
        for label, color in [("No event", COLOR_MUTED), ("Event day", COLOR_ML)]:
            sub = promo_plot[promo_plot["promo_label"] == label]
            fig_promo.add_trace(go.Bar(x=sub["cat_id"], y=sub["avg_sales"], name=label, marker_color=color))
        base_layout(fig_promo, barmode="group", title="Avg. sales: event day vs. normal day", yaxis_title="Avg. units", height=320)
        st.plotly_chart(fig_promo, width="stretch", theme=None)

    st.caption(
        "Weekends and calendar events (used as the `promo_flag` / `snap_CA` features) visibly shift "
        "demand — this is exactly the signal the lag/rolling/calendar features are built to capture."
    )

# ==========================================================================
elif section == "3. Does ML help?":
    st.title("Yes — mainly by removing systematic bias")
    st.markdown(
        "At the individual item-store level, the naive seasonal baseline "
        "already gets a WMAPE of ~80% (demand at this granularity is noisy). "
        "ML brings that down — but the bigger story is in the second chart below."
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Naive seasonal"], y=[g_wmape_naive * 100], marker_color=COLOR_NAIVE, name="Naive seasonal", showlegend=False))
    fig.add_trace(go.Bar(x=["ML (GradientBoosting)"], y=[g_wmape_ml * 100], marker_color=COLOR_ML, name="ML", showlegend=False))
    fig.add_annotation(x="ML (GradientBoosting)", y=g_wmape_ml * 100, text=f"-{(g_wmape_naive-g_wmape_ml)*100:.1f} pp",
                        showarrow=True, arrowhead=2, ay=-40, font={"color": COLOR_ML, "size": 14})
    base_layout(fig, title="WMAPE — item × store level (lower is better)", yaxis_title="WMAPE (%)")
    st.plotly_chart(fig, width="stretch", theme=None)

    st.markdown("### But look at Bias, not just WMAPE")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=["Naive seasonal"], y=[g_bias_naive * 100], marker_color=COLOR_NAIVE, showlegend=False))
    fig2.add_trace(go.Bar(x=["ML (GradientBoosting)"], y=[g_bias_ml * 100], marker_color=COLOR_ML, showlegend=False))
    fig2.add_hline(y=0, line_color=COLOR_MUTED, line_width=1)
    fig2.add_annotation(x="Naive seasonal", y=g_bias_naive * 100, text="under-forecasting",
                         showarrow=True, arrowhead=2, ay=40, font={"color": COLOR_NAIVE, "size": 13})
    fig2.add_annotation(x="ML (GradientBoosting)", y=g_bias_ml * 100, text="~neutral",
                         showarrow=True, arrowhead=2, ay=-40, font={"color": COLOR_ML, "size": 13})
    base_layout(fig2, title="Bias — item × store level (0% is the goal)", yaxis_title="Bias (%)")
    st.plotly_chart(fig2, width="stretch", theme=None)

    st.info(
        f"The naive baseline systematically **under-forecasts by {abs(g_bias_naive)*100:.1f}%** "
        f"— in production that means recurring stockouts. ML is nearly neutral "
        f"({g_bias_ml*100:+.1f}%). That shift matters more to a planner than the WMAPE gap.",
        icon="💡",
    )

# ==========================================================================
elif section == "4. Why Bias, not just error":
    st.title("WMAPE tells you how far off; Bias tells you which way to act")
    st.markdown(
        """
**WMAPE** (Weighted MAPE) measures the size of the error, regardless of
direction — it answers *"how much did we miss by, in volume terms?"*

**Bias** measures the direction — *(forecast − actual) / actual* — and it's
what actually drives inventory decisions:

- **Negative bias** (under-forecasting) → recurring stockouts, lost sales.
- **Positive bias** (over-forecasting) → excess inventory, markdowns, waste.

A model can have "acceptable" WMAPE while still being badly biased in one
direction — which is exactly what happens with the naive baseline here.
        """
    )
    comp = pd.DataFrame({
        "Model": ["Naive seasonal", "ML (GradientBoosting)"],
        "WMAPE (granular)": [f"{g_wmape_naive*100:.1f}%", f"{g_wmape_ml*100:.1f}%"],
        "Bias (granular)": [f"{g_bias_naive*100:+.1f}%", f"{g_bias_ml*100:+.1f}%"],
    })
    st.table(comp.set_index("Model"))
    st.caption("A planner reading only the WMAPE column would underestimate how much the naive baseline is actually costing in stockouts.")

# ==========================================================================
elif section == "5. The rollup effect":
    st.title("Item-level error looks scary. Category-level error is what S&OP sees.")
    st.markdown(
        """
Individual item-store forecasts are noisy by nature — a single store can
sell 2 units of a SKU one day and 8 the next, for reasons no model can
predict. But most Sales & Operations Planning (S&OP) decisions — production
volumes, replenishment to distribution centers — happen at the **category**
level, where individual errors partly cancel out.
        """
    )
    levels = ["Item × Store<br>(granular)", "Category<br>(aggregated rollup)"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=levels, y=[g_wmape_naive * 100, c_wmape_naive * 100], name="Naive seasonal", marker_color=COLOR_NAIVE))
    fig.add_trace(go.Bar(x=levels, y=[g_wmape_ml * 100, c_wmape_ml * 100], name="ML (GradientBoosting)", marker_color=COLOR_ML))
    fig.add_annotation(x=levels[1], y=c_wmape_ml * 100, text="15.0% — the number\nthat reaches S&OP",
                        showarrow=True, arrowhead=2, ay=-50, font={"color": COLOR_ML, "size": 13})
    base_layout(fig, barmode="group", title="WMAPE by aggregation level", yaxis_title="WMAPE (%)")
    st.plotly_chart(fig, width="stretch", theme=None)

    st.info(
        "WMAPE drops from ~75% to ~15–19% once aggregated to category — the same forecasts, "
        "a completely different read on 'how accurate are we.' This is why demand planning "
        "tools (like o9, SAP IBP) always report accuracy at multiple hierarchy levels, "
        "never just one.",
        icon="📊",
    )

# ==========================================================================
elif section == "6. Where the model struggles":
    st.title("Not all categories are equally forecastable")
    cat_wmape = (
        granular.groupby("cat_id")
        .apply(lambda g: wmape(g["sales"], g["pred_ml"]) * 100, include_groups=False)
        .reset_index(name="wmape")
        .sort_values("wmape")
    )
    fig = go.Figure(go.Bar(
        x=cat_wmape["wmape"], y=cat_wmape["cat_id"], orientation="h", marker_color=COLOR_ML,
        text=[f"{v:.1f}%" for v in cat_wmape["wmape"]], textposition="outside",
    ))
    base_layout(fig, title="ML WMAPE by category (item-level)", xaxis_title="WMAPE (%)", height=320)
    st.plotly_chart(fig, width="stretch", theme=None)

    best = cat_wmape.iloc[0]
    worst = cat_wmape.iloc[-1]
    st.markdown(
        f"""
- **{best['cat_id']}** is the easiest to forecast ({best['wmape']:.1f}% WMAPE) — likely higher,
  steadier volume per item.
- **{worst['cat_id']}** is the hardest ({worst['wmape']:.1f}% WMAPE) — lower, spikier
  demand, closer to intermittent than continuous.

**Practical implication:** a single accuracy target across all categories doesn't
make sense — {worst['cat_id']} needs a different service-level buffer than
{best['cat_id']}, independent of which forecasting method is used.
        """
    )

# ==========================================================================
elif section == "7. Model diagnostics":
    st.title("Is the model actually learning something, or just lucky?")
    st.markdown(
        """
Accuracy metrics (WMAPE, Bias) say *how far off* the forecast is on
average — they don't say *why*, or whether the model is exploiting real
signal versus overfitting noise. Three checks below look at that directly.
        """
    )

    y_true = granular["sales"].to_numpy()
    y_pred = granular["pred_ml"].to_numpy()
    residuals = y_true - y_pred
    r = np.corrcoef(y_true, y_pred)[0, 1]
    r2 = r**2

    st.markdown("#### 1. Actual vs. predicted — is there real correlation?")
    max_val = max(y_true.max(), y_pred.max())
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=y_true, y=y_pred, mode="markers", name="Item-day",
        marker={"color": COLOR_ML, "size": 5, "opacity": 0.35},
    ))
    fig_scatter.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val], mode="lines", name="Perfect forecast (y = x)",
        line={"color": COLOR_MUTED, "width": 1.5, "dash": "dash"},
    ))
    fig_scatter.add_annotation(
        x=max_val * 0.05, y=max_val * 0.92, xanchor="left",
        text=f"Pearson r = {r:.2f}  (R² = {r2:.2f})",
        showarrow=False, font={"color": "#0b0b0b", "size": 13},
        bgcolor=SURFACE, bordercolor=GRID, borderwidth=1,
    )
    base_layout(fig_scatter, height=420, title="Actual vs. predicted sales (holdout, all items)",
                xaxis_title="Actual units", yaxis_title="Predicted units")
    st.plotly_chart(fig_scatter, width="stretch", theme=None)
    strength = "strong" if r >= 0.7 else "moderate" if r >= 0.4 else "weak"
    st.caption(
        f"r = {r:.2f} (R² = {r2:.2f}): a {strength} positive correlation — the model explains "
        f"a real majority of the variance in daily demand, not noise. This doesn't contradict the "
        f"~73% WMAPE seen earlier: WMAPE is dominated by low-volume days where even a small absolute "
        f"miss is a large percentage error, while correlation reflects how well the model tracks the "
        f"overall shape of demand, including the high-volume days that matter most for inventory."
    )

    st.markdown("#### 2. Residuals — is the model biased for specific volume ranges?")
    fig_resid = go.Figure(go.Histogram(x=residuals, nbinsx=60, marker_color=COLOR_ML))
    fig_resid.add_vline(x=0, line_color=COLOR_NAIVE, line_width=2)
    fig_resid.add_vline(x=float(np.mean(residuals)), line_color=COLOR_ACTUAL, line_width=1.5, line_dash="dot")
    base_layout(fig_resid, height=360, title="Residuals (actual − predicted)", xaxis_title="Residual (units)", yaxis_title="Count")
    st.plotly_chart(fig_resid, width="stretch", theme=None)
    st.caption(
        f"Mean residual = {np.mean(residuals):+.2f} units (dotted line), close to the orange zero line — "
        "consistent with the near-zero Bias reported earlier. The distribution is right-skewed: the model "
        "misses by more on the (rarer) high-demand spike days than on typical days, which is expected — "
        "spikes are driven by one-off events a lag/rolling-stat model can't fully anticipate."
    )

    st.markdown("#### 3. Feature importance — what is the model actually using?")
    fig_imp = go.Figure(go.Bar(
        x=feature_importance["importance"], y=feature_importance["feature"],
        orientation="h", marker_color=COLOR_ML,
    ))
    fig_imp.update_yaxes(autorange="reversed")
    base_layout(fig_imp, height=420, title="GradientBoostingRegressor feature importance", xaxis_title="Relative importance")
    st.plotly_chart(fig_imp, width="stretch", theme=None)
    top_feature = feature_importance.iloc[0]["feature"]
    st.caption(
        f"Top feature: **{top_feature}** — recent sales history dominates, which is expected for demand "
        "forecasting (the strongest predictor of tomorrow's demand is usually yesterday's/last week's), "
        "with calendar and price/promo features contributing secondary signal. This is a useful sanity "
        "check: if a feature like a raw ID code had come out on top, that would flag overfitting/leakage "
        "rather than genuine seasonal or promotional signal."
    )

    st.divider()
    st.markdown("#### 4. Why this model, what it changes day-to-day, and how to push it further")

    st.markdown(
        """
**Why `GradientBoostingRegressor`, specifically.** Demand history like this
is tabular, non-linear, and full of interaction effects (a price cut means
something different on a weekend than midweek) — exactly the pattern
tree-based gradient boosting is built for, without needing the manual
feature scaling a linear model or neural net would. `scikit-learn`'s
implementation was chosen over LightGBM/XGBoost deliberately: no extra
native/compiled dependency, one `pip`/`uv` install, easy to reason about —
appropriate for a 180-series sample. At the full 30k-series scale, LightGBM
would be the practical choice mainly for **training speed**, not accuracy —
gradient boosting is gradient boosting; the histogram-based split-finding
is what changes.
        """
    )

    st.markdown("**What this means in day-to-day planning terms:**")
    stockout_reduction = abs(g_bias_naive) - abs(g_bias_ml)
    st.markdown(
        f"""
- Moving Bias from **{g_bias_naive*100:+.1f}%** to **{g_bias_ml*100:+.1f}%** means a planner using
  this model's numbers to set replenishment quantities would stop
  systematically under-ordering by ~{stockout_reduction*100:.1f} percentage points of volume —
  fewer recurring stockouts on the affected SKUs, without needing a manual
  safety-stock correction bolted on afterward.
- A {(g_wmape_naive-g_wmape_ml)*100:.1f} pp WMAPE improvement at the item level compounds at the
  category level (Section 5) — the forecast that reaches an S&OP meeting is
  measurably more trustworthy, which in practice means planners spend less
  time manually overriding it.
- None of this requires a "black box": feature importance above is
  inspectable, so a planner can be told *why* a number moved (e.g., a price
  drop or an upcoming weekend), not just given the number.
        """
    )

    st.markdown("**Where hyperparameter tuning would realistically help:**")
    tuning_df = pd.DataFrame([
        {"Hyperparameter": "n_estimators / learning_rate", "Current": "300 / 0.05", "Tuning direction": "Joint grid — more trees at a lower learning rate typically improves accuracy at the cost of training time; diminishing returns past a point specific to this data size."},
        {"Hyperparameter": "max_depth", "Current": "4", "Tuning direction": "Shallow trees here to avoid overfitting on a 180-series sample. On the full dataset (30k series), depth 5–7 usually captures more item-specific interaction effects safely."},
        {"Hyperparameter": "subsample", "Current": "1.0 (default)", "Tuning direction": "Sub-sampling rows per tree (e.g. 0.7–0.9, i.e. stochastic gradient boosting) usually reduces variance and improves holdout WMAPE — a likely first tuning move."},
        {"Hyperparameter": "min_samples_leaf", "Current": "1 (default)", "Tuning direction": "Raising this (e.g. 20–50) smooths predictions for low-volume, intermittent items — directly targets the HOBBIES weakness seen in Section 6."},
    ])
    st.table(tuning_df.set_index("Hyperparameter"))
    st.caption(
        "Proper tuning would use `RandomizedSearchCV` (or Optuna) with **time-series cross-validation** "
        "— never a random k-fold, which would leak future data into training the same way a random "
        "train/test split would. Given the noise floor at item-store granularity (Section 6), the "
        "larger, more reliable accuracy gain is architectural — forecasting at a less noisy grain "
        "(e.g., item × region) and disaggregating down — rather than squeezing more out of this "
        "model's hyperparameters alone."
    )

# ==========================================================================
elif section == "8. Explore an item":
    st.title("Actual vs. forecast, item by item")
    item_ids = sorted(granular["id"].unique())
    selected_id = st.selectbox("Item", item_ids)
    item_df = granular[granular["id"] == selected_id].sort_values("date")
    item_wmape_ml = wmape(item_df["sales"], item_df["pred_ml"]) * 100
    item_wmape_naive = wmape(item_df["sales"], item_df["pred_naive"]) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=item_df["date"], y=item_df["sales"], name="Actual",
                              mode="lines+markers", line={"color": COLOR_ACTUAL, "width": 2}))
    fig.add_trace(go.Scatter(x=item_df["date"], y=item_df["pred_naive"], name="Naive seasonal",
                              mode="lines", line={"color": COLOR_NAIVE, "width": 2, "dash": "dot"}))
    fig.add_trace(go.Scatter(x=item_df["date"], y=item_df["pred_ml"], name="ML (GradientBoosting)",
                              mode="lines", line={"color": COLOR_ML, "width": 2}))
    base_layout(fig, height=440, title=f"{selected_id} — 8-week holdout", yaxis_title="Units sold")
    st.plotly_chart(fig, width="stretch", theme=None)

    col1, col2 = st.columns(2)
    col1.metric(f"WMAPE — {selected_id} (ML)", f"{item_wmape_ml:.1f}%", f"{(item_wmape_ml-item_wmape_naive):+.1f} pp vs. naive", delta_color="inverse")
    col2.metric("Category", item_df["cat_id"].iloc[0])
    st.caption("Pick a few different items — notice how much noisier low-volume items are than high-volume ones, regardless of model.")

# ==========================================================================
elif section == "Technology & Methodology":
    st.title("Technology & Methodology")
    st.markdown(
        "Built as a hands-on exploration of demand planning fundamentals ahead of an "
        "interview for a demand planning / data science role."
    )

    st.markdown("### Data source")
    st.markdown(
        """
**[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)**
— a Kaggle competition dataset built from real Walmart sales history
(2011–2016, 10 stores, 3 US states, 3,049 products). Chosen deliberately
over a synthetic dataset: it is the standard public benchmark in demand
forecasting research and practice, so results here are comparable to a
body of published work rather than tuned to an artificial signal.
        """
    )

    st.markdown("### Technology stack")
    stack_df = pd.DataFrame([
        {"Layer": "Data source & ETL", "Tools": "Kaggle API (`kagglehub`), pandas"},
        {"Layer": "Modeling", "Tools": "scikit-learn (`GradientBoostingRegressor`), numpy"},
        {"Layer": "Dashboard", "Tools": "Streamlit, Plotly"},
        {"Layer": "Environment & dependencies", "Tools": "uv (`pyproject.toml` / `uv.lock`)"},
        {"Layer": "Testing & CI", "Tools": "pytest, ruff, GitHub Actions"},
        {"Layer": "Version control", "Tools": "git / GitHub"},
    ])
    st.table(stack_df.set_index("Layer"))

    st.markdown("### Methodology")
    st.markdown(
        """
1. **Data acquisition** — downloaded the M5 dataset via the Kaggle API
   (`kagglehub`), after accepting the competition rules.
2. **ETL** — reshaped the wide `sales_train_validation.csv` into a long,
   one-row-per-item-store-day table; merged in calendar (date, weekday,
   events) and weekly price data. Full detail in **"2. Data & ETL."**
3. **Exploratory analysis** — checked scale (zero-sales frequency, daily
   volume distribution), weekly seasonality, and the effect of calendar
   events on demand *before* building any model, to sanity-check what a
   model should be able to learn.
4. **Feature engineering** — lag features (1/7/14/28 days), rolling
   mean/std (7/28 days), calendar features, and price/promo signal.
5. **Validation design** — a **time-based** train/holdout split (last 8
   weeks held out), not a random split. A random split would leak future
   information into training and overstate accuracy — the model must only
   ever see the past, matching how it would be used in production.
6. **Modeling** — a naive seasonal baseline (same-weekday historical
   average) against `GradientBoostingRegressor`, deliberately a simple,
   well-understood model rather than a heavier gradient-boosting library,
   to keep the focus on the demand-planning framing rather than model
   tuning.
7. **Evaluation** — **WMAPE** and **Bias**, chosen over plain MAPE/RMSE
   because they're the metrics demand planning teams actually act on;
   computed at both the item-store and category (rollup) level. Full
   detail in **"7. Model diagnostics"**: correlation, residual analysis,
   and feature importance, so the accuracy numbers aren't taken on faith.
        """
    )

    st.caption("Source code: see the repository this app is deployed from.")
