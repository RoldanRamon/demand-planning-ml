"""Streamlit dashboard for the M5 demand forecasting case study.

Structured as a narrative walkthrough (sidebar) rather than a grid of loose
charts: each section makes one point and uses a chart as evidence. All
numbers are read from the artifacts in results/ (produced by
`python -m src.pipeline`), so the prose never drifts from the data.
"""
from __future__ import annotations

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
COLOR_VIOLET = "#4a3aa7"
COLOR_MUTED = "#898781"
SURFACE = "#fcfcfb"
GRID = "#e1e0d9"
INK = "#0b0b0b"
MUTED_INK = "#52514e"


def wmape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()


@st.cache_data
def load() -> dict[str, pd.DataFrame]:
    def rd(name, **kw):
        return pd.read_csv(RESULTS_DIR / name, **kw)
    return {
        "granular": rd("m5_forecast_results.csv", parse_dates=["date"]),
        "category": rd("m5_forecast_results_category.csv", parse_dates=["date"]),
        "daily_category": rd("eda_daily_category.csv", parse_dates=["date"]),
        "dow": rd("eda_dow_seasonality.csv"),
        "promo": rd("eda_promo_effect.csv"),
        "eda_summary": rd("eda_summary.csv"),
        "feature_importance": rd("feature_importance.csv"),
        "backtest": rd("backtest_windows.csv"),
        "fva": rd("fva_by_category.csv"),
        "horizon": rd("horizon_comparison.csv"),
        "coverage": rd("interval_coverage.csv"),
        "money": rd("money_impact.csv"),
        "summary": rd("metrics_summary.csv"),
    }


def base_layout(fig, height=380, has_legend=True, **kwargs):
    title = kwargs.pop("title", None)
    if title is not None:
        kwargs["title"] = {"text": title, "font": {"color": INK}}
    axis = lambda: {"gridcolor": GRID, "zeroline": False, "color": MUTED_INK,
                    "tickfont": {"color": MUTED_INK}, "title": {"font": {"color": MUTED_INK}},
                    "linecolor": GRID}
    fig.update_layout(
        height=height,
        margin={"t": 45, "l": 10, "r": 10, "b": 55 if has_legend else 10},
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        font={"color": INK},
        legend=({"orientation": "h", "yanchor": "top", "y": -0.15, "xanchor": "left",
                 "x": 0, "font": {"color": INK}, "bgcolor": "rgba(0,0,0,0)"}
                if has_legend else {}),
        xaxis=axis(), yaxis=axis(),
        **kwargs,
    )
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", theme=None)


d = load()
s = d["summary"].iloc[0]
H = int(s["horizon_days"])
N_SERIES = int(d["granular"]["id"].nunique())

st.set_page_config(page_title="Demand Planning — M5 Forecast", layout="wide",
                   initial_sidebar_state="expanded")

# --- Sidebar ------------------------------------------------------------
st.sidebar.title("Demand Planning")
st.sidebar.caption("M5 (Walmart) forecast case study")
SECTIONS = [
    "1. The problem",
    "2. Data & ETL",
    "3. Does ML help?",
    "4. Why Bias, not just error",
    "5. Forecast Value Added",
    "6. The rollup effect",
    "7. Backtesting stability",
    "8. Prediction intervals",
    "9. Forecast horizon",
    "10. Where the model struggles",
    "11. Model diagnostics",
    "12. Business impact",
    "13. Explore an item",
    "Technology & Methodology",
]
section = st.sidebar.radio("Story", SECTIONS, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(
    f"Store CA_1, {N_SERIES} series, {H}-day operational horizon, rolling-origin backtested. "
    "Baseline: naive seasonal. Model: HistGradientBoosting (Poisson)."
)
st.sidebar.markdown(
    "[GitHub repo](https://github.com/RoldanRamon/demand-planning-ml) · "
    "[Kaggle notebook](https://www.kaggle.com/code/ramonroldan/m5-demand-planning-with-machine-learning)"
)

# ==========================================================================
if section == "1. The problem":
    st.title("Can machine learning improve demand forecasts?")
    st.markdown(
        f"""
Every demand plan is a bet: forecast too high and you tie up cash in excess
inventory; forecast too low and you stock out. Retail and CPG supply chains
run on this trade-off every week, for every SKU, at every location.

This project tests that question on **real retail data** (the M5 / Walmart
dataset) with a genuinely operational setup: forecasting a **{H}-day
horizon** the way a demand plan is actually built — weeks ahead, using only
information known at the planning moment — and validating it across
**multiple rolling time windows**, not a single lucky slice.

Walk through the sections on the left, or jump to **"13. Explore an item"**
for individual forecasts.
        """
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("WMAPE — ML (granular)", f"{s['wmape_ml_granular']:.1f}%")
    c2.metric("Bias — ML (granular)", f"{s['bias_ml_granular']:+.1f}%")
    c3.metric("WMAPE — ML (category)", f"{s['wmape_ml_category']:.1f}%")
    c4.metric("Forecast Value Added", f"{s['fva_overall']:+.1f}%",
              help="Relative WMAPE improvement over the naive baseline.")

# ==========================================================================
elif section == "2. Data & ETL":
    st.title("Where the data comes from, and what we do to it")
    st.markdown(
        """
This project deliberately uses **real retail data**, not a synthetic
dataset, so the noise, intermittency and scale are the genuine article.

**Source:** [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition dataset, hosted on **Kaggle**, built from ~5 years of real
Walmart sales across 10 stores, 3 US states and 3,049 products — the most
widely used public benchmark in demand forecasting. Downloaded via the
Kaggle API (`kagglehub`).

This app works on a **sample**: store `CA_1`, 60 items per category, to keep
the pipeline fast to iterate on. The same code generalizes to the full
30,490-series dataset.
        """
    )
    st.markdown("#### Raw files")
    st.table(pd.DataFrame([
        {"file": "sales_train_validation.csv", "grain": "item × store", "content": "daily unit sales, wide format"},
        {"file": "calendar.csv", "grain": "day", "content": "date, weekday, events/holidays, SNAP flags"},
        {"file": "sell_prices.csv", "grain": "item × store × week", "content": "weekly selling price"},
    ]).set_index("file"))

    st.markdown("#### ETL steps")
    st.markdown(
        """
1. **Reshape** the wide sales table to long (one row per item-store-day) with `pandas.melt`.
2. **Merge** calendar (date, weekday, event/SNAP signal) and weekly price data.
3. **Feature engineering** — horizon-aware lags, rolling mean/std, calendar and price/promo features (see *"9. Forecast horizon"* for why *horizon-aware* matters).
4. **Time-based split** — train on the past, hold out the future; never a random split.
        """
    )
    st.markdown("#### A first look (before any modeling)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Days covered", f"{int(d['eda_summary'].iloc[0]['n_days'])}")
    c2.metric("Series in sample", f"{int(d['eda_summary'].iloc[0]['n_series'])}")
    c3.metric("Zero-sales days", f"{d['eda_summary'].iloc[0]['pct_zero_sales_days']:.1f}%")
    c4.metric("Mean daily units", f"{d['eda_summary'].iloc[0]['mean_daily_sales']:.1f}")

    fig = go.Figure()
    for i, (cat, g) in enumerate(d["daily_category"].groupby("cat_id")):
        fig.add_trace(go.Scatter(x=g["date"], y=g["total_sales"], name=cat, mode="lines",
                                 line={"color": [COLOR_ML, COLOR_NAIVE, COLOR_VIOLET][i % 3], "width": 1.5}))
    base_layout(fig, title="Total daily sales by category (full history)", yaxis_title="Units sold")
    chart(fig)
    st.caption(
        f"{d['eda_summary'].iloc[0]['pct_zero_sales_days']:.1f}% of item-store-days have zero sales — "
        "typical of retail at SKU × store grain, and why WMAPE (not plain MAPE, which breaks at zero) is used."
    )

    left, right = st.columns(2)
    with left:
        order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dp = d["dow"].set_index("dow_name").reindex(order).reset_index()
        f1 = go.Figure(go.Bar(x=dp["dow_name"], y=dp["avg_sales"], marker_color=COLOR_ML))
        base_layout(f1, title="Weekly seasonality", yaxis_title="Avg. units", height=320, has_legend=False)
        chart(f1)
    with right:
        pp = d["promo"].copy()
        pp["lbl"] = pp["promo_flag"].map({0: "No event", 1: "Event day"})
        f2 = go.Figure()
        for lbl, col in [("No event", COLOR_MUTED), ("Event day", COLOR_ML)]:
            sub = pp[pp["lbl"] == lbl]
            f2.add_trace(go.Bar(x=sub["cat_id"], y=sub["avg_sales"], name=lbl, marker_color=col))
        base_layout(f2, barmode="group", title="Event day vs. normal day", yaxis_title="Avg. units", height=320)
        chart(f2)

# ==========================================================================
elif section == "3. Does ML help?":
    st.title("Yes — and it holds up under honest validation")
    st.markdown(
        f"""
At a **{H}-day operational horizon**, forecasting individual item-store
demand is genuinely hard — but the ML model (histogram gradient boosting
with a Poisson loss, appropriate for count data) beats the naive seasonal
baseline on the metric that matters most, and does so **consistently across
rolling windows** (Section 7), not just once.
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("WMAPE (granular)", f"{s['wmape_ml_granular']:.1f}%",
              f"{s['wmape_ml_granular']-s['wmape_naive_granular']:+.1f} pp vs. naive", delta_color="inverse")
    c2.metric("Bias (granular)", f"{s['bias_ml_granular']:+.1f}%",
              f"{abs(s['bias_ml_granular'])-abs(s['bias_naive_granular']):+.1f} pp |bias|", delta_color="inverse")
    c3.metric("Forecast Value Added", f"{s['fva_overall']:+.1f}%")

    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Naive seasonal"], y=[s["wmape_naive_granular"]], marker_color=COLOR_NAIVE, showlegend=False))
    fig.add_trace(go.Bar(x=["ML (Poisson HistGBR)"], y=[s["wmape_ml_granular"]], marker_color=COLOR_ML, showlegend=False))
    fig.add_annotation(x="ML (Poisson HistGBR)", y=s["wmape_ml_granular"],
                       text=f"-{s['wmape_naive_granular']-s['wmape_ml_granular']:.1f} pp",
                       showarrow=True, arrowhead=2, ay=-40, font={"color": COLOR_ML, "size": 14})
    base_layout(fig, title="WMAPE — item × store (lower is better)", yaxis_title="WMAPE (%)", has_legend=False)
    chart(fig)
    st.info(
        "WMAPE at item-store grain looks high on its own — that's the nature of daily SKU demand. "
        "The point is **relative**: the model adds measurable value over the baseline (Section 5), "
        "the error shrinks dramatically when aggregated (Section 6), and the improvement is stable (Section 7).",
        icon="💡",
    )

# ==========================================================================
elif section == "4. Why Bias, not just error":
    st.title("WMAPE tells you how far off; Bias tells you which way to act")
    st.markdown(
        """
**WMAPE** measures error magnitude, regardless of direction.
**Bias** — *(forecast − actual) / actual* — measures direction, and it is
what drives inventory decisions:

- **Negative bias** (under-forecasting) → recurring stockouts, lost sales.
- **Positive bias** (over-forecasting) → excess inventory, markdowns, waste.

A model can have "acceptable" WMAPE while being badly biased one way.
        """
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Naive seasonal"], y=[s["bias_naive_granular"]], marker_color=COLOR_NAIVE, showlegend=False))
    fig.add_trace(go.Bar(x=["ML (Poisson HistGBR)"], y=[s["bias_ml_granular"]], marker_color=COLOR_ML, showlegend=False))
    fig.add_hline(y=0, line_color=COLOR_MUTED, line_width=1)
    base_layout(fig, title="Bias — item × store (0% is the goal)", yaxis_title="Bias (%)", has_legend=False)
    chart(fig)
    st.table(pd.DataFrame({
        "Model": ["Naive seasonal", "ML (Poisson HistGBR)"],
        "WMAPE": [f"{s['wmape_naive_granular']:.1f}%", f"{s['wmape_ml_granular']:.1f}%"],
        "Bias": [f"{s['bias_naive_granular']:+.1f}%", f"{s['bias_ml_granular']:+.1f}%"],
    }).set_index("Model"))

# ==========================================================================
elif section == "5. Forecast Value Added":
    st.title("Forecast Value Added — is the model worth running?")
    st.markdown(
        """
**FVA** is the demand-planning discipline's core sanity check: it measures
how much a forecast improves on a simple, free baseline. A model with
**negative FVA is destroying value** — you'd be better off (and cheaper)
just using the naive method. Mature planning organizations track FVA on
every forecast step precisely to strip out effort that doesn't help.

Here, FVA is the relative WMAPE reduction of the ML model over the naive
seasonal baseline, broken down by category:
        """
    )
    fva = d["fva"].sort_values("fva_pct")
    fig = go.Figure(go.Bar(
        x=fva["fva_pct"], y=fva["cat_id"], orientation="h",
        marker_color=[COLOR_NAIVE if v < 0 else COLOR_ML for v in fva["fva_pct"]],
        text=[f"{v:+.1f}%" for v in fva["fva_pct"]], textposition="outside",
    ))
    fig.add_vline(x=0, line_color=COLOR_MUTED, line_width=1)
    base_layout(fig, title="FVA by category (positive = ML beats naive)", xaxis_title="FVA (%)", height=320, has_legend=False)
    chart(fig)
    pos = (d["fva"]["fva_pct"] > 0).sum()
    st.info(
        f"The model delivers positive FVA in {pos} of {len(d['fva'])} categories. "
        "Overall FVA is reported on the headline; the category breakdown shows where the ML "
        "effort actually pays off and where a simpler method would do — exactly the call a "
        "planning team makes when deciding where to focus modeling.",
        icon="📈",
    )

# ==========================================================================
elif section == "6. The rollup effect":
    st.title("Item-level error looks scary. Category-level error is what S&OP sees.")
    st.markdown(
        """
Individual item-store forecasts are noisy by nature. But most Sales &
Operations Planning (S&OP) decisions — production volumes, DC replenishment —
happen at the **category** level, where individual errors partly cancel out.
        """
    )
    levels = ["Item × Store<br>(granular)", "Category<br>(aggregated rollup)"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=levels, y=[s["wmape_naive_granular"], s["wmape_naive_category"]], name="Naive seasonal", marker_color=COLOR_NAIVE))
    fig.add_trace(go.Bar(x=levels, y=[s["wmape_ml_granular"], s["wmape_ml_category"]], name="ML (Poisson HistGBR)", marker_color=COLOR_ML))
    fig.add_annotation(x=levels[1], y=s["wmape_ml_category"],
                       text=f"{s['wmape_ml_category']:.1f}% — the number<br>that reaches S&OP",
                       showarrow=True, arrowhead=2, ay=-50, font={"color": COLOR_ML, "size": 13})
    base_layout(fig, barmode="group", title="WMAPE by aggregation level", yaxis_title="WMAPE (%)")
    chart(fig)
    st.info(
        f"Two honest takeaways. First, the same forecasts read completely differently by level — "
        f"~{s['wmape_ml_granular']:.0f}% at item grain collapses to ~{s['wmape_ml_category']:.0f}% "
        f"aggregated, which is why demand planning tools (o9, SAP IBP) always report accuracy across "
        f"the hierarchy. Second, at the category level the ML and naive methods essentially **converge** "
        f"({s['wmape_ml_category']:.1f}% vs {s['wmape_naive_category']:.1f}%): aggregation cancels out "
        f"the item-level noise the model was fighting, so a simpler method is competitive there. The "
        f"model earns its keep at the **granular** level — bias and item-level accuracy — where "
        f"replenishment decisions are actually made.",
        icon="📊",
    )

# ==========================================================================
elif section == "7. Backtesting stability":
    st.title("One good window can be luck. Backtesting shows if the edge is real.")
    st.markdown(
        f"""
A single holdout can flatter (or unfairly punish) a model. **Rolling-origin
backtesting** retrains the model at {len(d['backtest'])} successive
cut-offs and scores each on the following {H}-day window — the
time-series-correct analogue of cross-validation (training data always
precedes the window it's scored on). If the model's edge over the baseline
holds across windows, it's real, not a fluke.
        """
    )
    bt = d["backtest"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt["window_end"], y=bt["wmape_naive"], name="Naive seasonal",
                             mode="lines+markers", line={"color": COLOR_NAIVE, "width": 2, "dash": "dot"}))
    fig.add_trace(go.Scatter(x=bt["window_end"], y=bt["wmape_ml"], name="ML (Poisson HistGBR)",
                             mode="lines+markers", line={"color": COLOR_ML, "width": 2}))
    base_layout(fig, title="WMAPE across rolling-origin windows", yaxis_title="WMAPE (%)", xaxis_title="Window end")
    chart(fig)

    c1, c2 = st.columns(2)
    c1.metric("Mean FVA across windows", f"{s['backtest_fva_mean']:+.1f}%")
    c2.metric("FVA std. dev. across windows", f"{s['backtest_fva_std']:.1f} pp",
              help="Lower = the model's advantage is more consistent over time.")
    fig2 = go.Figure(go.Bar(x=bt["window_end"], y=bt["fva_pct"], marker_color=COLOR_ML,
                            text=[f"{v:+.1f}%" for v in bt["fva_pct"]], textposition="outside"))
    fig2.add_hline(y=0, line_color=COLOR_MUTED, line_width=1)
    base_layout(fig2, title="Forecast Value Added per window", yaxis_title="FVA (%)", xaxis_title="Window end", height=320, has_legend=False)
    chart(fig2)
    st.caption("Reporting mean **and** spread of FVA is the honest way to state a model's edge — a single number hides whether it's reliable.")

# ==========================================================================
elif section == "8. Prediction intervals":
    st.title("A point forecast isn't enough — inventory needs the range")
    st.markdown(
        f"""
Safety stock and service levels are set from the **distribution** of demand,
not its mean. So beyond a point forecast, the model also predicts an
**{int(d['coverage'].iloc[0]['nominal_coverage'])}% prediction interval**
(10th–90th percentile) using **quantile loss** — the same gradient-boosting
model trained to predict percentiles instead of the mean.

A well-calibrated interval should contain the actual value about
{int(d['coverage'].iloc[0]['nominal_coverage'])}% of the time:
        """
    )
    cov = d["coverage"].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Nominal coverage", f"{cov['nominal_coverage']:.0f}%")
    c2.metric("Empirical coverage", f"{cov['empirical_coverage']:.1f}%",
              help="Share of holdout actuals that fell inside the predicted interval.")
    c3.metric("Mean interval width", f"{cov['mean_interval_width']:.1f} units")

    g = d["granular"]
    top_items = g.groupby("id")["sales"].sum().sort_values(ascending=False).index.tolist()
    item = st.selectbox("Item", top_items)
    idf = g[g["id"] == item].sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["pred_upper"], mode="lines",
                             line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["pred_lower"], mode="lines", fill="tonexty",
                             fillcolor="rgba(42,120,214,0.15)", line={"width": 0}, name="80% interval"))
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["pred_ml"], mode="lines", name="ML point forecast",
                             line={"color": COLOR_ML, "width": 2}))
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["sales"], mode="lines+markers", name="Actual",
                             line={"color": COLOR_ACTUAL, "width": 2}))
    base_layout(fig, height=440, title=f"{item} — point forecast + 80% interval", yaxis_title="Units sold")
    chart(fig)
    st.caption(
        f"Empirical coverage ({cov['empirical_coverage']:.0f}%) sits above the nominal 80%, so the "
        "intervals are slightly **conservative** — safe for service levels, but a candidate for "
        "tightening (calibrating the quantiles) to avoid over-stocking. The band is the model's own "
        "uncertainty — wider where demand is harder to pin down — and is what a planner turns into safety stock."
    )

# ==========================================================================
elif section == "9. Forecast horizon":
    st.title("Forecasting the right way: no peeking at yesterday")
    st.markdown(
        f"""
A subtle but critical point. It's easy to build a model that uses
**yesterday's sales** (`lag_1`) to predict today — and get flattering
accuracy. But a real demand plan is made **weeks ahead**: when you forecast
day *t+{H}*, you don't yet know the sales of days *t+1 … t+{H}-1*.

So every feature here is **horizon-aware**: for a {H}-day plan, the model may
only use information knowable at the planning moment (lags ≥ {H} days,
rolling stats shifted by {H}). The chart shows the honesty tax — an
optimistic D+1 setup vs. the operational D+{H} one used everywhere else in
this dashboard:
        """
    )
    h = d["horizon"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=h["horizon"], y=h["wmape"], name="WMAPE", marker_color=COLOR_ML,
                         text=[f"{v:.1f}%" for v in h["wmape"]], textposition="outside"))
    base_layout(fig, title="WMAPE: optimistic D+1 vs. operational horizon", yaxis_title="WMAPE (%)", height=340, has_legend=False)
    chart(fig)
    opt = h[h["horizon_days"] == 1].iloc[0]
    ope = h[h["horizon_days"] == H].iloc[0]
    st.info(
        f"D+1 looks better ({opt['wmape']:.1f}% vs {ope['wmape']:.1f}% WMAPE) purely because it "
        f"secretly uses recent sales the operational plan can't have. Reporting the optimistic number "
        f"would overstate real-world accuracy — a common, quiet way forecasting projects mislead "
        f"themselves. The whole dashboard reports the honest D+{H} figures.",
        icon="⚠️",
    )

# ==========================================================================
elif section == "10. Where the model struggles":
    st.title("Not all categories are equally forecastable")
    g = d["granular"]
    cw = (g.groupby("cat_id").apply(lambda x: wmape(x["sales"], x["pred_ml"]) * 100, include_groups=False)
          .reset_index(name="wmape").sort_values("wmape"))
    fig = go.Figure(go.Bar(x=cw["wmape"], y=cw["cat_id"], orientation="h", marker_color=COLOR_ML,
                           text=[f"{v:.1f}%" for v in cw["wmape"]], textposition="outside"))
    base_layout(fig, title="ML WMAPE by category (item-level)", xaxis_title="WMAPE (%)", height=320, has_legend=False)
    chart(fig)
    best, worst = cw.iloc[0], cw.iloc[-1]
    st.markdown(
        f"""
- **{best['cat_id']}** is easiest ({best['wmape']:.1f}% WMAPE) — higher, steadier volume per item.
- **{worst['cat_id']}** is hardest ({worst['wmape']:.1f}% WMAPE) — lower, spikier, closer to intermittent demand.

**Implication:** a single accuracy target across all categories doesn't make
sense — {worst['cat_id']} needs a different service-level buffer than
{best['cat_id']}, independent of forecasting method.
        """
    )

# ==========================================================================
elif section == "11. Model diagnostics":
    st.title("Is the model actually learning, or just lucky?")
    g = d["granular"]
    y_true, y_pred = g["sales"].to_numpy(), g["pred_ml"].to_numpy()
    residuals = y_true - y_pred
    r = float(np.corrcoef(y_true, y_pred)[0, 1])

    st.markdown("#### 1. Actual vs. predicted")
    mx = max(y_true.max(), y_pred.max())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Item-day",
                             marker={"color": COLOR_ML, "size": 5, "opacity": 0.35}))
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", name="Perfect (y = x)",
                             line={"color": COLOR_MUTED, "width": 1.5, "dash": "dash"}))
    fig.add_annotation(x=mx * 0.05, y=mx * 0.92, xanchor="left", text=f"Pearson r = {r:.2f}  (R² = {r**2:.2f})",
                       showarrow=False, font={"color": INK, "size": 13}, bgcolor=SURFACE, bordercolor=GRID, borderwidth=1)
    base_layout(fig, height=420, title="Actual vs. predicted (holdout)", xaxis_title="Actual units", yaxis_title="Predicted units")
    chart(fig)
    strength = "strong" if r >= 0.7 else "moderate" if r >= 0.4 else "weak"
    st.caption(f"r = {r:.2f}: a {strength} correlation — the model tracks the shape of demand, "
               "including the high-volume days that matter most for inventory, not just noise.")

    st.markdown("#### 2. Residuals")
    fig2 = go.Figure(go.Histogram(x=residuals, nbinsx=60, marker_color=COLOR_ML))
    fig2.add_vline(x=0, line_color=COLOR_NAIVE, line_width=2)
    base_layout(fig2, height=340, title="Residuals (actual − predicted)", xaxis_title="Residual (units)", yaxis_title="Count", has_legend=False)
    chart(fig2)
    st.caption(f"Mean residual = {residuals.mean():+.2f} units — consistent with the small negative Bias "
               f"({s['bias_ml_granular']:+.1f}%, a slight under-forecast). Right-skew: the model misses "
               "more on rare high-demand spikes than on typical days, as expected.")

    st.markdown("#### 3. Permutation feature importance")
    fi = d["feature_importance"].sort_values("importance")
    fig3 = go.Figure(go.Bar(x=fi["importance"], y=fi["feature"], orientation="h", marker_color=COLOR_ML))
    base_layout(fig3, height=440, title="Permutation importance (MAE drop when shuffled)", xaxis_title="Importance", has_legend=False)
    chart(fig3)
    top = d["feature_importance"].sort_values("importance", ascending=False).iloc[0]["feature"]
    st.caption(f"Measured by **permutation importance** (accuracy lost when a feature is shuffled) — more "
               f"honest than tree split-counts. Top feature: **{top}**. Recent-history features dominating "
               "is the expected, healthy pattern; a raw ID code on top would signal leakage.")

    st.divider()
    st.markdown("#### 4. Why this model, and how to push it further")
    st.markdown(
        """
**Why `HistGradientBoostingRegressor` (scikit-learn).** Demand history is
tabular, non-linear and full of interactions (a price cut behaves
differently on a weekend) — the sweet spot for gradient boosting. The
histogram-based variant (the technique LightGBM popularized) trains in
seconds, which is what makes the rolling backtest above practical, with **no
extra native dependency**. Its **Poisson loss** fits non-negative count
demand, and its **quantile loss** gives the prediction intervals — one model
family covering point and uncertainty forecasts.

**Where tuning would realistically help:**
        """
    )
    st.table(pd.DataFrame([
        {"Hyperparameter": "max_iter / learning_rate", "Current": "300 / 0.05", "Direction": "More iterations at a lower rate usually helps until diminishing returns; cheap to search here."},
        {"Hyperparameter": "max_depth / max_leaf_nodes", "Current": "4", "Direction": "Deeper trees (5–7) on the full 30k-series data capture more item-specific interactions safely."},
        {"Hyperparameter": "l2_regularization", "Current": "0 (default)", "Direction": "Adding L2 smooths predictions for low-volume, intermittent items — targets the hardest category."},
        {"Hyperparameter": "min_samples_leaf", "Current": "20 (default)", "Direction": "Raising it further reduces overfitting on spiky, sparse series."},
    ]).set_index("Hyperparameter"))
    st.caption(
        "Proper tuning would use `RandomizedSearchCV` (or Optuna) with **time-series cross-validation** — "
        "never a random k-fold, which leaks the future. Given the noise floor at item-store grain, the "
        "larger gain is architectural — forecasting at a less noisy grain (item × region) and "
        "disaggregating — rather than squeezing hyperparameters alone."
    )

# ==========================================================================
elif section == "12. Business impact":
    st.title("What the accuracy gain is worth, in plain terms")
    m = d["money"].iloc[0]
    st.markdown(
        f"""
Accuracy percentages don't move planners — money and stockouts do. Over the
{int(m['window_days'])}-day holdout on this 180-item sample, translating the
**bias** of each method into demand volume × mean selling price
(${m['mean_sell_price']:.2f}) gives a tangible read on what the forecast
would cost in practice.
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Naive: under-provisioned demand", f"${m['naive_gap_value']:,.0f}",
              help="Actual demand the naive plan would have failed to cover (units short × mean price).")
    c2.metric("ML: under-provisioned demand", f"${m['ml_gap_value']:,.0f}")
    c3.metric("Exposure avoided by ML", f"${m['avoided_value']:,.0f}", delta_color="normal")

    fig = go.Figure(go.Bar(
        x=["Naive seasonal", "ML (Poisson HistGBR)"],
        y=[m["naive_gap_value"], m["ml_gap_value"]],
        marker_color=[COLOR_NAIVE, COLOR_ML],
        text=[f"${m['naive_gap_value']:,.0f}", f"${m['ml_gap_value']:,.0f}"], textposition="outside",
    ))
    base_layout(fig, title="Under-provisioned demand value (lower = fewer stockouts)", yaxis_title="USD", height=340, has_legend=False)
    chart(fig)
    st.caption(
        "Illustrative, not a P&L: it prices the *systematic* forecast gap, not every individual miss, and "
        "on a 180-item sample of one store. But it's the right *shape* of argument — scaled to 30k series "
        "across the chain, closing a structural under-forecast is a material working-capital and "
        "service-level number, which is exactly why the o9 / SAP IBP investment exists."
    )

# ==========================================================================
elif section == "13. Explore an item":
    st.title("Actual vs. forecast, item by item")
    g = d["granular"]
    item = st.selectbox("Item", sorted(g["id"].unique()))
    idf = g[g["id"] == item].sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["sales"], name="Actual",
                             mode="lines+markers", line={"color": COLOR_ACTUAL, "width": 2}))
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["pred_naive"], name="Naive seasonal",
                             mode="lines", line={"color": COLOR_NAIVE, "width": 2, "dash": "dot"}))
    fig.add_trace(go.Scatter(x=idf["date"], y=idf["pred_ml"], name="ML (Poisson HistGBR)",
                             mode="lines", line={"color": COLOR_ML, "width": 2}))
    base_layout(fig, height=440, title=f"{item} — {H}-day holdout", yaxis_title="Units sold")
    chart(fig)
    c1, c2 = st.columns(2)
    iw_ml = wmape(idf["sales"], idf["pred_ml"]) * 100
    iw_nv = wmape(idf["sales"], idf["pred_naive"]) * 100
    c1.metric(f"WMAPE — {item} (ML)", f"{iw_ml:.1f}%", f"{iw_ml-iw_nv:+.1f} pp vs. naive", delta_color="inverse")
    c2.metric("Category", idf["cat_id"].iloc[0])
    st.caption("Low-volume items are noisier than high-volume ones regardless of model — the reason category-level accuracy (Section 6) reads so differently.")

# ==========================================================================
elif section == "Technology & Methodology":
    st.title("Technology & Methodology")
    st.markdown("A hands-on case study in demand planning, built on real retail data.")

    st.markdown("### Data source")
    st.markdown(
        """
**[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)**
— a Kaggle competition dataset from real Walmart sales (2011–2016, 10 stores,
3 US states, 3,049 products), the standard public benchmark in demand
forecasting. Downloaded via the Kaggle API.
        """
    )
    st.markdown("### Technology stack")
    st.table(pd.DataFrame([
        {"Layer": "Data & ETL", "Tools": "Kaggle API (kagglehub), pandas"},
        {"Layer": "Modeling", "Tools": "scikit-learn — HistGradientBoostingRegressor (Poisson + quantile loss)"},
        {"Layer": "Validation", "Tools": "rolling-origin backtesting, horizon-aware features"},
        {"Layer": "Dashboard", "Tools": "Streamlit, Plotly"},
        {"Layer": "Env & deps", "Tools": "uv (pyproject.toml / uv.lock)"},
        {"Layer": "Testing & CI", "Tools": "pytest (incl. leakage tests), ruff, GitHub Actions"},
        {"Layer": "Version control", "Tools": "git / GitHub"},
    ]).set_index("Layer"))
    st.markdown("### Methodology")
    st.markdown(
        f"""
1. **Acquisition** — M5 via the Kaggle API.
2. **ETL** — reshape wide→long, merge calendar + weekly price (Section 2).
3. **Exploratory analysis** — scale, zero-sales frequency, seasonality, event effects, *before* modeling.
4. **Horizon-aware feature engineering** — leak-free lags/rolling stats for a {H}-day plan (Section 9).
5. **Validation design** — time-based split **and** rolling-origin backtesting (Section 7); never a random split.
6. **Modeling** — naive seasonal baseline vs. Poisson histogram gradient boosting; quantile models for intervals.
7. **Evaluation** — WMAPE, Bias, **FVA**, prediction-interval coverage, and a business-value framing, at item and category level.
8. **Engineering** — modular `src/` package, unit tests including **data-leakage tests**, linting and CI.
        """
    )
    st.caption("Source code: see the repository this app is deployed from.")
