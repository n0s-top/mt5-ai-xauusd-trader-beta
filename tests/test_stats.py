"""Tests for overfitting-aware statistics (DSR, PBO)."""

from __future__ import annotations

import numpy as np
import pytest

from src.research.stats import (
    deflated_sharpe,
    probability_of_overfitting,
    sharpe_ratio,
)


def test_sharpe_positive_for_positive_returns():
    r = np.random.default_rng(0).normal(0.01, 0.02, size=500)
    assert sharpe_ratio(r) > 0


def test_deflated_sharpe_in_range_and_penalizes_trials():
    r = np.random.default_rng(1).normal(0.01, 0.02, size=500)
    dsr_one = deflated_sharpe(r, n_trials=1)
    dsr_many = deflated_sharpe(r, n_trials=200, trial_sharpe_variance=0.1)
    assert 0.0 <= dsr_one <= 1.0
    assert 0.0 <= dsr_many <= 1.0
    # More trials -> lower deflated Sharpe.
    assert dsr_many <= dsr_one


def test_pbo_low_when_strategy_consistently_best():
    rng = np.random.default_rng(0)
    a = rng.normal(0.02, 0.003, size=100)
    b = rng.normal(-0.02, 0.003, size=100)
    pbo = probability_of_overfitting(np.column_stack([a, b]), n_splits=4)
    assert pbo < 0.5


def test_pbo_high_when_is_best_underperforms_oos():
    rng = np.random.default_rng(1)
    half = 50
    # Strategy 0 wins in-sample (first half) but loses OOS (second half).
    a = np.concatenate([rng.normal(0.02, 0.003, half), rng.normal(-0.02, 0.003, 100 - half)])
    b = np.concatenate([rng.normal(-0.02, 0.003, half), rng.normal(0.02, 0.003, 100 - half)])
    pbo = probability_of_overfitting(np.column_stack([a, b]), n_splits=4)
    assert pbo > 0.5


def test_pbo_validates_inputs():
    with pytest.raises(ValueError):
        probability_of_overfitting(np.zeros((10, 1)), n_splits=4)
    with pytest.raises(ValueError):
        probability_of_overfitting(np.zeros((10, 2)), n_splits=3)
