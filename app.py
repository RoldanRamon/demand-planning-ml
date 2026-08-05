"""
Streamlit dashboard for the demand forecasting results (M5 / Walmart).

Structured as a short narrative rather than a grid of loose charts: each
section in the sidebar makes one point (baseline vs. ML, why bias matters,
why aggregation level matters, where the model struggles), with the chart
as evidence for that point rather than the whole story.

Reads the CSVs produced by `src/m5_forecast.py` (results/).
"""
from pathlib import Path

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
    return granular, category


def base_layout(fig, height=380, **kwargs):
    fig.update_layout(
        height=height,
        margin={"t": 40, "l": 10, "r": 10, "b": 10},
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        font={"color": "#0b0b0b"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        xaxis={"gridcolor": GRID, "zeroline": False},
        yaxis={"gridcolor": GRID, "zeroline": False},
        **kwargs,
    )
    return fig


st.set_page_config(page_title="Demand Planning — M5 Forecast", layout="wide", initial_sidebar_state="expanded")
granular, category = load_data()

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
        "2. Does ML help?",
        "3. Why Bias, not just error",
        "4. The rollup effect",
        "5. Where the model struggles",
        "6. Explore an item",
        "About this project",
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

Use the sections on the left to walk through the analysis, or jump straight
to **"6. Explore an item"** to see individual forecasts.
        """
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("WMAPE — ML (granular)", f"{g_wmape_ml*100:.1f}%")
    col2.metric("Bias — ML (granular)", f"{g_bias_ml*100:+.1f}%")
    col3.metric("WMAPE — ML (category rollup)", f"{c_wmape_ml*100:.1f}%")

# ==========================================================================
elif section == "2. Does ML help?":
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
    st.plotly_chart(fig, width="stretch")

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
    st.plotly_chart(fig2, width="stretch")

    st.info(
        f"The naive baseline systematically **under-forecasts by {abs(g_bias_naive)*100:.1f}%** "
        f"— in production that means recurring stockouts. ML is nearly neutral "
        f"({g_bias_ml*100:+.1f}%). That shift matters more to a planner than the WMAPE gap.",
        icon="💡",
    )

# ==========================================================================
elif section == "3. Why Bias, not just error":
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
elif section == "4. The rollup effect":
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
    st.plotly_chart(fig, width="stretch")

    st.info(
        "WMAPE drops from ~75% to ~15–19% once aggregated to category — the same forecasts, "
        "a completely different read on 'how accurate are we.' This is why demand planning "
        "tools (like o9, SAP IBP) always report accuracy at multiple hierarchy levels, "
        "never just one.",
        icon="📊",
    )

# ==========================================================================
elif section == "5. Where the model struggles":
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
    st.plotly_chart(fig, width="stretch")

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
elif section == "6. Explore an item":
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
    st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns(2)
    col1.metric(f"WMAPE — {selected_id} (ML)", f"{item_wmape_ml:.1f}%", f"{(item_wmape_ml-item_wmape_naive):+.1f} pp vs. naive", delta_color="inverse")
    col2.metric("Category", item_df["cat_id"].iloc[0])
    st.caption("Pick a few different items — notice how much noisier low-volume items are than high-volume ones, regardless of model.")

# ==========================================================================
elif section == "About this project":
    st.title("About this project")
    st.markdown(
        """
Built as a hands-on exploration of demand planning fundamentals ahead of an
interview for a demand planning / data science role, using the real
**M5 Forecasting - Accuracy** dataset (Walmart, via Kaggle) rather than a
toy dataset.

**Pipeline**

1. Reshape M5's wide format (`calendar`, `sales_train_validation`,
   `sell_prices`) into one row per item-store-day.
2. Engineer lag (1/7/14/28-day), rolling mean/std, calendar and price/promo
   features.
3. Time-based split (train on the past, 8-week holdout) — not a random split,
   to mirror how a forecast is actually used in production.
4. Compare a naive seasonal baseline against `GradientBoostingRegressor`
   (scikit-learn).
5. Evaluate with **WMAPE** and **Bias**, at both the item-store and category
   levels.

**Stack:** Python, pandas, scikit-learn, Streamlit, Plotly — dependencies
managed with `uv`, CI on GitHub Actions (lint + unit tests on the metric
functions).

Source code: see the repository this app is deployed from.
        """
    )
