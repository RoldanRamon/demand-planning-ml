# Demand Planning with Machine Learning

![CI](https://github.com/RoldanRamon/demand-planning-ml/actions/workflows/ci.yml/badge.svg)

**[▶ Live dashboard](https://demand-planning-ml-ramon.streamlit.app/)** ·
**[Kaggle notebook](https://www.kaggle.com/code/ramonroldan/m5-demand-planning-with-machine-learning)**

Forecasting daily product demand on the real **M5 Forecasting - Accuracy**
dataset (Walmart, via Kaggle) with an operational, honestly-validated setup —
a statistical baseline vs. gradient boosting — evaluated with the metrics
demand planning teams actually act on: **WMAPE**, **Bias**, **Forecast Value
Added (FVA)**, and prediction-interval coverage, at both item and category
level.

![Dashboard](docs/dashboard.jpg)

## Why this project

A hands-on case study in demand planning fundamentals: how forecast accuracy
is measured in a supply chain context, why aggregation level and forecast
horizon change the answer, and where ML earns its keep over a naive baseline —
built on real retail data rather than a toy dataset.

## What makes it more than "train a model"

- **Horizon-honest forecasting** — features are leak-free for a real
  28-day-ahead plan (no secretly using yesterday's sales); the dashboard
  quantifies the accuracy "tax" of doing it honestly.
- **Rolling-origin backtesting** — the model is retrained at 4 successive
  cut-offs, so its edge over the baseline is shown to be stable, not a
  one-window fluke.
- **Forecast Value Added (FVA)** — the demand-planning KPI for "is this
  model worth running?", reported overall and per category.
- **Prediction intervals** — quantile models give an 80% interval with a
  coverage check, because inventory needs the range, not just the mean.
- **Poisson loss** — appropriate for non-negative count demand.
- **Business framing** — the bias reduction translated into an illustrative
  dollar value of avoided under-provisioning.
- **Engineering** — modular `src/` package, unit tests **including
  data-leakage tests**, linting and CI.

## Pipeline

```mermaid
flowchart LR
    A[M5 raw data<br/>calendar / sales / prices] --> B[ETL<br/>reshape to long, merge]
    B --> C[Horizon-aware features<br/>leak-free lags, rolling, calendar]
    C --> D{Time-based split<br/>+ rolling-origin backtest}
    D --> E1[Baseline<br/>naive seasonal]
    D --> E2[ML<br/>Poisson HistGBR]
    D --> E3[Quantile models<br/>80% interval]
    E1 --> F[Evaluate: WMAPE, Bias, FVA, coverage]
    E2 --> F
    E3 --> F
    F --> G1[Granular<br/>item x store]
    F --> G2[Aggregated<br/>category rollup]
```

## Dashboard

An interactive Streamlit app (`app.py`) walks through the analysis as a
narrative — data & ETL, results, FVA, the rollup effect, backtesting,
prediction intervals, forecast horizon, diagnostics, and business impact:

```bash
uv run streamlit run app.py
```

## Project structure

```
.
├── app.py                    # Streamlit dashboard (narrative + charts)
├── src/
│   ├── config.py             # paths, scope, hyperparameters
│   ├── etl.py                # load & reshape M5, EDA aggregates
│   ├── features.py           # horizon-aware, leak-free feature engineering
│   ├── metrics.py            # WMAPE, Bias, FVA
│   ├── models.py             # naive baseline, Poisson + quantile HistGBR
│   ├── backtest.py           # rolling-origin backtesting
│   └── pipeline.py           # orchestration; writes results/*.csv
├── tests/                    # unit tests incl. data-leakage tests
├── .github/workflows/ci.yml  # lint (ruff) + tests on every push
├── data/                     # M5 CSVs (gitignored, see setup)
├── results/                  # metric artifacts consumed by the dashboard
├── docs/dashboard.jpg        # dashboard screenshot
├── pyproject.toml            # dependencies, managed with uv
└── requirements.txt          # exported for Streamlit Community Cloud
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle account.

```bash
uv sync

# Download the M5 dataset (accept the competition rules first at
# https://kaggle.com/competitions/m5-forecasting-accuracy/rules)
uv run python -c "import kagglehub; print(kagglehub.competition_download('m5-forecasting-accuracy'))"
# then symlink/copy the resulting CSVs into ./data/

uv run python -m src.pipeline    # regenerate results/*.csv
uv run streamlit run app.py       # explore the dashboard
uv run pytest                      # run the test suite (incl. leakage tests)
```

## Notes

- Model is scikit-learn's `HistGradientBoostingRegressor` — histogram-based
  gradient boosting (the technique LightGBM popularized), fast enough to
  backtest across windows with no heavy native dependency.
- Runs on a sample (one store, 60 items/category) for fast iteration; the
  same pipeline generalizes to the full 30,490-series dataset.
