import numpy as np
import pytest

from src.metrics import bias, forecast_value_added, wmape


def test_wmape_perfect_forecast_is_zero():
    y_true = np.array([10.0, 20.0, 30.0])
    assert wmape(y_true, y_true) == 0.0


def test_wmape_known_value():
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([12.0, 8.0])
    # |12-10| + |8-10| = 4, over sum(|y_true|) = 20 -> 0.2
    assert wmape(y_true, y_pred) == 0.2


def test_bias_overforecast_is_positive():
    assert bias(np.array([10.0, 10.0]), np.array([12.0, 12.0])) == 0.2


def test_bias_underforecast_is_negative():
    assert bias(np.array([10.0, 10.0]), np.array([8.0, 8.0])) == -0.2


def test_fva_positive_when_model_beats_baseline():
    # baseline WMAPE 0.80, model 0.72 -> 10% relative improvement
    assert forecast_value_added(0.80, 0.72) == pytest.approx(0.1)


def test_fva_negative_when_model_worse_than_baseline():
    assert forecast_value_added(0.50, 0.60) < 0
