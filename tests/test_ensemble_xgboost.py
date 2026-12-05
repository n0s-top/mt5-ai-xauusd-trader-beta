"""Tests for opt-in gradient-boosting integration into the ensemble.

Import-safe: skips when numpy is unavailable so minimal CI still passes.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.dynamic_ensemble import DynamicEnsemble
from src.models.ensemble import EnsembleModel

np = pytest.importorskip("numpy")


def test_default_ensemble_contract_is_three_models():
    """Default ensemble must remain PPO + Dreamer + LSTM (no xgboost)."""
    ensemble = EnsembleModel()
    assert set(ensemble.weights.keys()) == {"ppo", "dreamer", "lstm"}
    assert ensemble.xgboost_model is None


def test_add_model_renormalizes_to_sum_one():
    ensemble = DynamicEnsemble(model_names=["a", "b"])
    assert ensemble.get_weights() == pytest.approx({"a": 0.5, "b": 0.5})

    weights = ensemble.add_model("c", weight=0.2)
    assert set(weights.keys()) == {"a", "b", "c"}
    assert sum(weights.values()) == pytest.approx(1.0)
    # c receives 0.2 / (1.0 + 0.2) of the mass.
    assert weights["c"] == pytest.approx(0.2 / 1.2)
    assert "c" in ensemble.model_names
    assert "c" in ensemble._history


def test_add_model_is_idempotent_on_weight():
    ensemble = DynamicEnsemble(model_names=["a"])
    ensemble.add_model("b", weight=0.5)
    first = ensemble.get_weights()["b"]
    ensemble.add_model("b", weight=0.0)
    assert ensemble.get_weights()["b"] == pytest.approx(first)


def test_load_xgboost_disabled_preserves_default():
    """Loading with an unavailable backend must not alter the ensemble."""
    ensemble = EnsembleModel()
    ensemble.load_xgboost(backend="disabled")
    assert ensemble.xgboost_model is None
    assert set(ensemble.weights.keys()) == {"ppo", "dreamer", "lstm"}


def test_model_monitor_auto_disable_skips_model():
    """A model disabled by the online monitor must be skipped during predict."""
    from src.monitoring.model_monitor import OnlineModelMonitor

    mon = OnlineModelMonitor(min_samples=1)
    mon.disable("ppo", "test")
    ensemble = EnsembleModel(model_monitor=mon)
    assert ensemble._is_model_enabled("ppo") is False
    assert ensemble._is_model_enabled("lstm") is True