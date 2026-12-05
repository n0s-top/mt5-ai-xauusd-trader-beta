"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/models/xgboost_model.py

Gradient-boosted decision-tree specialist for the hybrid ensemble.

Provides a tree-based "specialist" voter that models non-linear feature
interactions which neural/RL members may miss. The implementation is
backend-agnostic and degrades gracefully:

    1. XGBoost      (``xgboost.XGBClassifier``)      - preferred
    2. LightGBM     (``lightgbm.LGBMClassifier``)    - fallback
    3. scikit-learn (``HistGradientBoostingClassifier``) - always-available fallback
    4. Disabled     (returns a neutral HOLD signal)   - last resort

The model implements the standardized :class:`BaseModel` interface so it can be
dropped into :class:`~src.models.ensemble.EnsembleModel` via
:meth:`~src.models.dynamic_ensemble.DynamicEnsemble.add_model` without altering
the default ensemble contract.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.core.constants import ModelAction, SignalDirection
from src.core.schemas import ModelSignal
from src.models.base_model import BaseModel

logger = logging.getLogger(__name__)

__all__ = ["GradientBoostingModel"]

# Canonical 3-class label space (aligned with ModelAction ordering).
_N_CLASSES = 3


class GradientBoostingModel(BaseModel):
    """
    Tree-ensemble specialist implementing the :class:`BaseModel` interface.

    The wrapper hides backend selection, feature sanitization, class alignment
    and (de)serialization behind a single, robust ``predict``/``train`` API.

    Attributes:
        backend: Name of the resolved backend
            (``"xgboost"``, ``"lightgbm"``, ``"sklearn"`` or ``"disabled"``).
        model: The underlying fitted estimator, or ``None`` when disabled.
        input_dim: Expected number of input features per sample.
    """

    def __init__(
        self,
        input_dim: int = 140,
        model_path: str | Path | None = None,
        backend: str = "auto",
        device: str = "cpu",
        **model_kwargs: Any,
    ) -> None:
        """
        Initialize the gradient-boosting specialist.

        Args:
            input_dim: Number of input features per sample.
            model_path: Optional path to a persisted estimator (joblib format).
            backend: One of ``"auto"``, ``"xgboost"``, ``"lightgbm"``,
                ``"sklearn"`` or ``"disabled"``. ``"auto"`` selects the best
                available backend.
            device: Accepted for interface parity with neural models; unused.
            **model_kwargs: Extra keyword arguments forwarded to the estimator
                constructor. Unknown keys for a given backend are filtered out.
        """
        self.logger = logger
        self.input_dim = int(input_dim)
        self.device = device
        self.backend = "disabled"
        self.model: Any = None

        if backend != "disabled":
            self._init_backend(backend, model_kwargs)

        if model_path is not None and self.model is not None:
            self.load(model_path)

    # ------------------------------------------------------------------ setup
    def _init_backend(self, backend: str, model_kwargs: dict[str, Any]) -> None:
        """Resolve and instantiate the strongest available backend."""
        order = {
            "auto": ["xgboost", "lightgbm", "sklearn"],
            "xgboost": ["xgboost"],
            "lightgbm": ["lightgbm"],
            "sklearn": ["sklearn"],
        }.get(backend, [])

        if not order:
            self.logger.warning("Unknown gradient-boosting backend %r; disabled.", backend)
            return

        for candidate in order:
            try:
                if candidate == "xgboost":
                    from xgboost import XGBClassifier

                    params = self._filter_kwargs(
                        model_kwargs,
                        {
                            "n_estimators",
                            "max_depth",
                            "learning_rate",
                            "subsample",
                            "colsample_bytree",
                            "reg_lambda",
                            "random_state",
                            "n_jobs",
                            "tree_method",
                        },
                    )
                    params.setdefault("n_estimators", 200)
                    params.setdefault("max_depth", 4)
                    params.setdefault("learning_rate", 0.05)
                    params.setdefault("subsample", 0.8)
                    params.setdefault("colsample_bytree", 0.8)
                    params.setdefault("random_state", 42)
                    params.setdefault("n_jobs", -1)
                    params.setdefault("tree_method", "hist")
                    self.model = XGBClassifier(**params)
                elif candidate == "lightgbm":
                    from lightgbm import LGBMClassifier

                    params = self._filter_kwargs(
                        model_kwargs,
                        {
                            "n_estimators",
                            "max_depth",
                            "learning_rate",
                            "subsample",
                            "colsample_bytree",
                            "reg_lambda",
                            "random_state",
                            "n_jobs",
                        },
                    )
                    params.setdefault("n_estimators", 200)
                    params.setdefault("max_depth", 4)
                    params.setdefault("learning_rate", 0.05)
                    params.setdefault("random_state", 42)
                    params.setdefault("n_jobs", -1)
                    self.model = LGBMClassifier(**params)
                else:  # sklearn
                    from sklearn.ensemble import HistGradientBoostingClassifier

                    params = self._filter_kwargs(
                        model_kwargs,
                        {
                            "max_iter",
                            "max_leaf_nodes",
                            "learning_rate",
                            "l2_regularization",
                            "max_depth",
                            "random_state",
                        },
                    )
                    params.setdefault("max_iter", 200)
                    params.setdefault("max_leaf_nodes", 15)
                    params.setdefault("learning_rate", 0.05)
                    params.setdefault("random_state", 42)
                    self.model = HistGradientBoostingClassifier(**params)

                self.backend = candidate
                self.logger.info("GradientBoostingModel backend=%s", candidate)
                return
            except ImportError:
                continue
            except Exception as exc:  # pragma: no cover - defensive
                self.logger.warning("Backend %s failed to initialize: %s", candidate, exc)
                continue

        self.logger.warning("No gradient-boosting backend available; model disabled.")

    @staticmethod
    def _filter_kwargs(kwargs: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
        """Return only the kwargs accepted by a specific backend."""
        return {k: v for k, v in kwargs.items() if k in allowed}

    # -------------------------------------------------------------- utilities
    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        """Sanitize and shape input to ``(n_samples, input_dim)``."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D features, got {arr.ndim}D")

        # Align feature width to the trained input dimension.
        if arr.shape[1] > self.input_dim:
            arr = arr[:, : self.input_dim]
        elif arr.shape[1] < self.input_dim:
            pad = np.zeros((arr.shape[0], self.input_dim - arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)

        # Tree models cannot consume NaN/Inf; neutralize them deterministically.
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _aligned_probabilities(self, proba: np.ndarray) -> np.ndarray:
        """Map backend class probabilities onto the canonical 3-class space."""
        aligned = np.zeros(_N_CLASSES, dtype=np.float64)
        classes = getattr(self.model, "classes_", list(range(_N_CLASSES)))
        for idx, cls in enumerate(classes):
            action = int(cls)
            if 0 <= action < _N_CLASSES:
                aligned[action] = float(proba[idx])
        total = aligned.sum()
        if total > 1e-9:
            aligned /= total
        else:
            aligned = np.full(_N_CLASSES, 1.0 / _N_CLASSES, dtype=np.float64)
        return aligned

    # ----------------------------------------------------------------- public
    def predict(self, features: np.ndarray, **kwargs: Any) -> ModelSignal:
        """
        Generate a 3-class trading signal from feature vectors.

        Args:
            features: Array of shape ``(n_features,)`` or ``(n_samples, n_features)``.
            **kwargs: Ignored; accepted for interface parity.

        Returns:
            A :class:`ModelSignal` with direction, confidence and class
            probabilities. Returns a neutral HOLD when the model is disabled or
            on unexpected errors.
        """
        if self.model is None or self.backend == "disabled":
            return ModelSignal(
                direction=SignalDirection.HOLD,
                confidence=0.0,
                metadata={"error": "GradientBoostingModel disabled: no backend available"},
            )

        try:
            x = self._prepare_features(features)
            proba = self.model.predict_proba(x)[0]
            aligned = self._aligned_probabilities(proba)
            action_idx = int(np.argmax(aligned))
            confidence = float(aligned[action_idx])
            return ModelSignal(
                direction=ModelAction(action_idx).to_direction(),
                confidence=confidence,
                metadata={
                    "probabilities": aligned.tolist(),
                    "backend": self.backend,
                },
            )
        except Exception as exc:
            self.logger.exception("GradientBoostingModel prediction failed: %s", exc)
            return ModelSignal(
                direction=SignalDirection.HOLD,
                confidence=0.0,
                metadata={"error": str(exc), "backend": self.backend},
            )

    def train(self, features: np.ndarray, labels: np.ndarray, **kwargs: Any) -> None:
        """
        Fit the underlying estimator on a 3-class supervised dataset.

        Args:
            features: Training matrix of shape ``(n_samples, n_features)``.
            labels: Integer labels in ``{0, 1, 2}`` aligned with
                :class:`~src.core.constants.ModelAction`.
            **kwargs: Ignored; accepted for interface parity.
        """
        if self.model is None or self.backend == "disabled":
            self.logger.error("Cannot train: no gradient-boosting backend available.")
            return

        x = self._prepare_features(features)
        y = np.asarray(labels).astype(int).ravel()
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"Feature/label mismatch: {x.shape[0]} samples vs {y.shape[0]} labels"
            )
        self.model.fit(x, y)
        self.logger.info("GradientBoostingModel trained | samples=%d", x.shape[0])

    def save(self, path: str | Path) -> None:
        """Persist the fitted estimator to ``path`` using joblib."""
        if self.model is None:
            self.logger.error("Cannot save: GradientBoostingModel has no model.")
            return
        import joblib

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "backend": self.backend, "input_dim": self.input_dim},
            save_path,
        )
        self.logger.info("GradientBoostingModel saved to %s", save_path)

    def load(self, path: str | Path) -> None:
        """Load a persisted estimator from ``path`` (joblib format)."""
        load_path = Path(path)
        if not load_path.exists():
            self.logger.error("Model file not found: %s", load_path)
            return
        try:
            import joblib

            state = joblib.load(load_path)
            self.model = state.get("model")
            self.backend = state.get("backend", self.backend)
            self.input_dim = int(state.get("input_dim", self.input_dim))
            self.logger.info("GradientBoostingModel loaded from %s", load_path)
        except Exception as exc:
            self.logger.exception("Failed to load GradientBoostingModel: %s", exc)
