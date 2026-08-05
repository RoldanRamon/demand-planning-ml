"""Central configuration for the demand forecasting pipeline.

Keeping paths and hyperparameters in one place makes the pipeline easy to
re-point (a different store, a longer horizon, more backtest windows)
without touching the modeling code.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# --- data scope ---------------------------------------------------------
STORE_ID = "CA_1"
N_ITEMS_PER_CAT = 60  # sample per category, keeps the pipeline fast to iterate

# --- validation design --------------------------------------------------
# Operational forecast horizon: a demand plan is built weeks ahead, so the
# model must predict a whole window using only data known at the origin.
FORECAST_HORIZON = 28  # days
TEST_DAYS = FORECAST_HORIZON  # length of each holdout window
N_BACKTEST_WINDOWS = 4  # rolling-origin windows for stability testing

# --- model --------------------------------------------------------------
RANDOM_STATE = 42
# 80% central prediction interval
QUANTILE_LOW = 0.1
QUANTILE_HIGH = 0.9
INTERVAL_NOMINAL_COVERAGE = QUANTILE_HIGH - QUANTILE_LOW
