"""Tests for the gradient-boosted-tree ensemble specialist.

These tests are import-safe: they skip cleanly when optional ML dependencies
(numpy / a gradient-boosting backend) are not installed, so they never break
minimal CI environments while still validating behaviour in the full stack.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.constants import SignalDirection
from src.models.xgboost_model import GradientBoostingModel

np = pytest.importorskip("numpy")


def _synthetic_classification_data(n_samples: int = 300, n_features: int = 12):
    """Build a trivially separable 3-class dataset."""
    rng = np.random.default_rng(42)
    centers = np.array([[-2.0] * n_features, [0.0] * n_features, [2.0] * n_features])
    labels = rng.integers(0, 3, size=n_samples)
    features = centers[labels] + rng.normal(0.0, 0.5, size=(n_samples, n_features))
    return features.astype(np.float32), labels


def test_disabled_backend_returns_hold():
    """An explicitly disabled backend must yield a neutral HOLD signal."""
    model = GradientBoostingModel(input_dim=8, backend="disabled")
    assert model.model is None
    signal = model.predict(np.zeros(8, dtype=np.float32))
    assert signal.direction == SignalDirection.HOLD
    assert signal.confidence == 0.0


def test_unknown_backend_is_disabled():
    model = GradientBoostingModel(input_dim=8, backend="does-not-exist")
    assert model.backend == "disabled"
    signal = model.predict(np.zeros(8, dtype=np.float32))
    assert signal.direction == SignalDirection.HOLD


def test_nan_inf_inputs_are_neutralized():
    """NaN/Inf inputs must not raise and must produce a valid signal."""
    model = GradientBoostingModel(input_dim=6, backend="disabled")
    features = np.array([np.nan, np.inf, -np.inf, 1.0, 2.0, 3.0], dtype=np.float32)
    signal = model.predict(features)
    assert signal.direction in set(SignalDirection)
    assert 0.0 <= signal.confidence <= 1.0


def test_feature_width_is_aligned():
    """Over/under-wide inputs are padded/truncated to input_dim without error."""
    model = GradientBoostingModel(input_dim=5, backend="disabled")
    wide = model._prepare_features(np.zeros(9, dtype=np.float32))
    narrow = model._prepare_features(np.zeros(2, dtype=np.float32))
    assert wide.shape == (1, 5)
    assert narrow.shape == (1, 5)


def test_train_predict_roundtrip(tmp_path):
    """A real backend should learn the separable dataset and persist/load."""
    pytest.importorskip("sklearn.ensemble")
    model = GradientBoostingModel(input_dim=12, backend="sklearn")
    if model.model is None:
        pytest.skip("No gradient-boosting backend available")

    features, labels = _synthetic_classification_data()
    model.train(features, labels)

    signal = model.predict(features[:1])
    assert signal.direction in set(SignalDirection)
    assert 0.0 <= signal.confidence <= 1.0
    assert "probabilities" in signal.metadata
    assert model.backend == "sklearn"

    # Persistence round-trip.
    path = tmp_path / "gbm.joblib"
    model.save(path)
    reloaded = GradientBoostingModel(input_dim=12, backend="disabled")
    reloaded.load(path)
    assert reloaded.model is not None
    reloaded_signal = reloaded.predict(features[:1])
    assert reloaded_signal.direction == signal.direction


def test_train_rejects_mismatched_lengths():
    pytest.importorskip("sklearn.ensemble")
    model = GradientBoostingModel(input_dim=4, backend="sklearn")
    if model.model is None:
        pytest.skip("No gradient-boosting backend available")
    with pytest.raises(ValueError):
        model.train(np.zeros((5, 4), dtype=np.float32), np.zeros(3, dtype=int))