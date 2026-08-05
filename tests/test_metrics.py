import numpy as np

from src.m5_forecast import bias, wmape


def test_wmape_perfect_forecast_is_zero():
    y_true = np.array([10.0, 20.0, 30.0])
    assert wmape(y_true, y_true) == 0.0


def test_wmape_known_value():
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([12.0, 8.0])
    # |12-10| + |8-10| = 4, over sum(|y_true|) = 20 -> 0.2
    assert wmape(y_true, y_pred) == 0.2


def test_bias_overforecast_is_positive():
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([12.0, 12.0])
    assert bias(y_true, y_pred) == 0.2


def test_bias_underforecast_is_negative():
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([8.0, 8.0])
    assert bias(y_true, y_pred) == -0.2
