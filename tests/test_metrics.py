"""Tests for sports forecasting calibration and scoring metrics."""

import numpy as np

from ml.modeling_v2 import (
    apply_temperature,
    expected_calibration_error,
    multiclass_brier,
    power_devig,
    rps_per_match,
)


def test_rps_and_brier_bounds() -> None:
    y = np.array([0, 2, 1])
    perfect = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    uniform = np.full((3, 3), 1.0 / 3.0)
    assert np.allclose(rps_per_match(y, perfect), 0.0, atol=1e-9)
    assert float(np.mean(rps_per_match(y, uniform))) > 0.15
    assert multiclass_brier(y, perfect) == 0.0
    assert expected_calibration_error(y, perfect) < 1e-6


def test_devig_and_temperature_scaling() -> None:
    fair = power_devig(np.array([[0.50, 0.30, 0.26]]))
    assert np.allclose(fair.sum(axis=1), 1.0, atol=1e-6)
    scaled = apply_temperature(np.array([[0.70, 0.20, 0.10]]), temperature=1.3)
    assert np.allclose(scaled.sum(axis=1), 1.0, atol=1e-6)
    assert scaled[0, 0] < 0.70
