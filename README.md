# Demand Planning with Machine Learning

Forecasting daily product demand on the real **M5 Forecasting - Accuracy**
dataset (Walmart, via Kaggle), comparing a statistical baseline against a
Machine Learning model — evaluated with the metrics demand planning teams
actually use in production: **WMAPE** and **Bias**, at both a granular
(item x store) and aggregated (category rollup) level.

## Why this project

Built as a hands-on exploration of demand planning fundamentals: how
forecast accuracy is measured in a supply chain context, why aggregation
level matters, and where ML earns its keep over a naive seasonal baseline.

## Pipeline

```mermaid
flowchart LR
    A[M5 raw data\ncalendar / sales / prices] --> B[Reshape to long format\none row per item-store-day]
    B --> C[Feature engineering\nlags, rolling stats,\ncalendar, price, promo]
    C --> D{Train / test split\ntime-based, 8-week holdout}
    D --> E1[Baseline\nnaive seasonal]
    D --> E2[ML model\nGradientBoostingRegressor]
    E1 --> F[Evaluate: WMAPE & Bias]
    E2 --> F
    F --> G1[Granular\nitem x store]
    F --> G2[Aggregated\ncategory rollup]
```

## Results

Store `CA_1`, sample of 60 items per category (180 series), 8-week holdout.

| Level                      | Model                  | WMAPE | Bias  |
|----------------------------|-------------------------|------:|------:|
| Item x Store (granular)    | Naive seasonal          | 79.7% | -7.5% |
| Item x Store (granular)    | ML (GradientBoosting)   | 72.7% | +0.7% |
| Category (aggregated)      | Naive seasonal          | 18.7% | -7.5% |
| Category (aggregated)      | ML (GradientBoosting)   | 15.0% | +0.7% |

Two takeaways that matter more in practice than the raw WMAPE numbers:

- **Bias improves the most.** The naive baseline systematically
  under-forecasts (-7.5%); the ML model is nearly neutral (+0.7%). Bias
  drives inventory decisions more directly than error magnitude does.
- **Rollup effect.** Error at the individual item level (72–80% WMAPE)
  looks alarming, but drops to 15–19% once aggregated to category — the
  level most S&OP decisions are actually made at.

ML WMAPE by category (granular): FOODS 60.6% | HOUSEHOLD 80.6% | HOBBIES 100.1%.

## Project structure

```
.
├── src/m5_forecast.py   # pipeline: features, baseline, ML, metrics
├── data/                # M5 CSVs (gitignored, see setup below)
├── results/             # forecast_results CSVs (granular + category)
└── pyproject.toml       # dependencies, managed with uv
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle account.

```bash
uv sync

# Download the M5 dataset (accept the competition rules first at
# https://kaggle.com/competitions/m5-forecasting-accuracy/rules)
uv run python -c "import kagglehub; print(kagglehub.competition_download('m5-forecasting-accuracy'))"
# then symlink/copy the resulting CSVs into ./data/

uv run python src/m5_forecast.py
```

## Notes

- Model is a plain `GradientBoostingRegressor` (scikit-learn) — no
  LightGBM/XGBoost dependency, kept deliberately simple to focus on the
  demand planning framing rather than model tuning.
- Sampled to one store / subset of items to keep runtime fast; the same
  pipeline generalizes to the full dataset.
