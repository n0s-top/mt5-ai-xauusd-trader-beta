"""Tests for the Kalman/OU regime classifier."""

from __future__ import annotations

import pytest

from src.models.kalman_regime import (
    KalmanFilter,
    MarketRegime,
    OUProcess,
    RegimeClassifier,
)


def test_kalman_converges_to_constant():
    kf = KalmanFilter()
    for _ in range(50):
        est = kf.update(100.0)
    assert est == pytest.approx(100.0, abs=1e-6)


def test_ou_zscore_zero_for_constant():
    ou = OUProcess(window=10)
    for _ in range(20):
        z = ou.update(5.0)
    assert z == pytest.approx(0.0)


def test_regime_undefined_then_mean_reverting():
    rc = RegimeClassifier(window=20)
    regime, _ = rc.update(100.0)
    assert regime == MarketRegime.UNDEFINED
    for _ in range(60):
        regime, z = rc.update(100.0)
    assert regime == MarketRegime.MEAN_REVERTING
    assert abs(z) < 1e-6


def test_kalman_rejects_bad_variance():
    with pytest.raises(ValueError):
        KalmanFilter(process_var=0.0)


def test_ou_window_validated():
    with pytest.raises(ValueError):
        OUProcess(window=1)
