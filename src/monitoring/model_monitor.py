"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/monitoring/model_monitor.py

Online model monitoring with automatic degradation detection and disable.

Tracks per-model win rate, profit factor, calibration error and a rolling
prediction-drift score. When a model's recent behaviour degrades past
configurable thresholds it is automatically disabled (latched) so the ensemble
stops consuming its signals until an operator explicitly re-enables it.

The implementation is pure-Python (no numpy) to stay import-safe and cheap to
run inside the trading hot-loop.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["ModelHealthSnapshot", "OnlineModelMonitor"]


@dataclass(frozen=True)
class ModelHealthSnapshot:
    """Point-in-time health view of a single model."""

    name: str
    samples: int
    win_rate: float
    profit_factor: float
    calibration_error: float
    drift_score: float
    enabled: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "samples": self.samples,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "calibration_error": self.calibration_error,
            "drift_score": self.drift_score,
            "enabled": self.enabled,
            "reason": self.reason,
        }


@dataclass
class _ModelState:
    history: deque[dict[str, float]] = field(default_factory=lambda: deque(maxlen=100))
    disabled: bool = False
    reason: str = ""


class OnlineModelMonitor:
    """
    Rolling health monitor with automatic model disabling.

    Args:
        window: Rolling window length per model.
        min_samples: Minimum samples before auto-disable can trigger.
        max_drift: Drift score above which a model is disabled (0..1).
        min_win_rate: Win rate below which a model is disabled (0..1).
        min_profit_factor: Profit factor below which a model is disabled.
        max_calibration_error: Brier/calibration error above which a model is
            disabled (0..1).
    """

    def __init__(
        self,
        window: int = 100,
        min_samples: int = 20,
        max_drift: float = 0.30,
        min_win_rate: float = 0.45,
        min_profit_factor: float = 1.0,
        max_calibration_error: float = 0.25,
    ) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.min_samples = min_samples
        self.max_drift = max_drift
        self.min_win_rate = min_win_rate
        self.min_profit_factor = min_profit_factor
        self.max_calibration_error = max_calibration_error
        self._states: dict[str, _ModelState] = {}

    # ------------------------------------------------------------- recording
    def _state(self, name: str) -> _ModelState:
        state = self._states.get(name)
        if state is None:
            state = _ModelState(history=deque(maxlen=self.window))
            self._states[name] = state
        return state

    def record(
        self,
        name: str,
        predicted: Any,
        actual: Any,
        confidence: float,
        profit: float = 0.0,
    ) -> None:
        """
        Record one prediction outcome for a model.

        Args:
            name: Model identifier.
            predicted: Predicted direction (compared for correctness).
            actual: Realized direction.
            confidence: Model confidence in ``[0, 1]`` (for calibration).
            profit: Realized P&L contribution of the decision (for profit factor).
        """
        correct = 1.0 if predicted == actual else 0.0
        confidence = float(min(max(confidence, 0.0), 1.0))
        brier = (confidence - correct) ** 2
        self._state(name).history.append(
            {
                "correct": correct,
                "confidence": confidence,
                "brier": brier,
                "profit": float(profit),
            }
        )

    # -------------------------------------------------------------- metrics
    def _metrics(self, name: str) -> dict[str, float]:
        state = self._state(name)
        history = list(state.history)
        n = len(history)
        if n == 0:
            return {
                "samples": 0,
                "win_rate": 0.5,
                "profit_factor": 0.0,
                "calibration_error": 0.0,
                "drift_score": 0.0,
            }

        win_rate = sum(h["correct"] for h in history) / n
        cal = sum(h["brier"] for h in history) / n

        gross_profit = sum(h["profit"] for h in history if h["profit"] > 0)
        gross_loss = abs(sum(h["profit"] for h in history if h["profit"] < 0))
        if gross_loss > 1e-9:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = math.inf
        else:
            profit_factor = 0.0

        # Drift: recent 20% accuracy vs full-window accuracy (0..1).
        drift = 0.0
        if n >= 10:
            split = max(1, n // 5)
            recent = history[-split:]
            recent_win = sum(h["correct"] for h in recent) / split
            drift = max(0.0, min(1.0, (win_rate - recent_win) / (win_rate + 1e-9) * 2.0))

        return {
            "samples": n,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "calibration_error": cal,
            "drift_score": drift,
        }

    # ------------------------------------------------------------ lifecycle
    def evaluate(self, name: str) -> tuple[bool, str]:
        """
        Determine whether a model should be disabled right now.

        Returns:
            ``(should_disable, reason)``. Never triggers before ``min_samples``.
        """
        m = self._metrics(name)
        if m["samples"] < self.min_samples:
            return False, ""

        if m["drift_score"] > self.max_drift:
            return True, f"drift {m['drift_score']:.2f} > {self.max_drift}"
        if m["win_rate"] < self.min_win_rate:
            return True, f"win_rate {m['win_rate']:.2f} < {self.min_win_rate}"
        if m["profit_factor"] < self.min_profit_factor:
            pf = m["profit_factor"]
            pf_txt = "inf" if math.isinf(pf) else f"{pf:.2f}"
            return True, f"profit_factor {pf_txt} < {self.min_profit_factor}"
        if m["calibration_error"] > self.max_calibration_error:
            return True, f"calibration {m['calibration_error']:.2f} > {self.max_calibration_error}"
        return False, ""

    def update(self, name: str) -> bool:
        """
        Evaluate a model and latch it disabled if degraded.

        Returns:
            ``True`` if the model is (now) disabled.
        """
        state = self._state(name)
        if state.disabled:
            return True
        should_disable, reason = self.evaluate(name)
        if should_disable:
            state.disabled = True
            state.reason = reason
            logger.warning("Model auto-disabled | model=%s | reason=%s", name, reason)
        return state.disabled

    def is_enabled(self, name: str) -> bool:
        """Return whether a model is currently allowed to contribute signals."""
        return not self._state(name).disabled

    def disable(self, name: str, reason: str = "manual") -> None:
        state = self._state(name)
        state.disabled = True
        state.reason = reason

    def enable(self, name: str) -> None:
        """Re-enable a model and clear its latch (history is preserved)."""
        state = self._state(name)
        state.disabled = False
        state.reason = ""

    def reset(self, name: str) -> None:
        """Clear all tracked history and latch state for a model."""
        self._states.pop(name, None)

    # -------------------------------------------------------------- reporting
    def snapshot(self, name: str | None = None) -> dict[str, Any]:
        """
        Return a health snapshot for one model or all models.

        ``profit_factor`` of ``inf`` is serialized as ``None`` for JSON safety.
        """
        names = [name] if name is not None else list(self._states.keys())
        result: dict[str, Any] = {}
        for model_name in names:
            state = self._state(model_name)
            m = self._metrics(model_name)
            pf = m["profit_factor"]
            result[model_name] = ModelHealthSnapshot(
                name=model_name,
                samples=int(m["samples"]),
                win_rate=float(m["win_rate"]),
                profit_factor=None if math.isinf(pf) else float(pf),
                calibration_error=float(m["calibration_error"]),
                drift_score=float(m["drift_score"]),
                enabled=not state.disabled,
                reason=state.reason,
            ).to_dict()
        return result
