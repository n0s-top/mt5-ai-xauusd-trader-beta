"""Tests for Monte Carlo robustness analysis."""

from __future__ import annotations

import numpy as np
import pytest

from src.research.monte_carlo import (
    block_bootstrap_paths,
    max_drawdown,
    monte_carlo_risk,
)


def test_max_drawdown():
    equity = np.array([1.0, 1.2, 0.9, 1.1])
    # peak 1.2, trough 0.9 -> 0.25
    assert max_drawdown(equity) == pytest.approx(0.25)


def test_block_bootstrap_shape():
    returns = np.random.default_rng(0).normal(0.001, 0.01, size=200)
    paths = block_bootstrap_paths(returns, n_paths=50, block_size=5, n_steps=200)
    assert paths.shape == (50, 200)


def test_monte_carlo_risk_keys():
    returns = np.random.default_rng(1).normal(0.0005, 0.01, size=300)
    stats = monte_carlo_risk(returns, n_paths=100, block_size=5)
    for key in (
        "dd_mean",
        "dd_median",
        "dd_p95",
        "return_mean",
        "return_median",
        "return_p05",
        "risk_of_ruin",
    ):
        assert key in stats
    assert 0.0 <= stats["risk_of_ruin"] <= 1.0


def test_empty_returns_raises():
    with pytest.raises(ValueError):
        block_bootstrap_paths(np.array([]))
