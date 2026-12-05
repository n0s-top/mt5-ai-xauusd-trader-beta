"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/models/kalman_regime.py

Kalman-filter trend estimate + Ornstein-Uhlenbeck mean-reversion regime.

A 1-D Kalman filter tracks the latent price level; the standardized residual
(z-score of price vs. the filtered level, normalized by innovation variance)
classifies the market into trending / mean-reverting / volatile. Trending
markets favour momentum; mean-reverting markets favour fade setups.

Concept re-implemented from public MIT references (Quant_Trading, XAU-Trading-Bot).
No third-party code is copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from enum import Enum

import numpy as np

__all__ = ["KalmanFilter", "MarketRegime", "OUProcess", "RegimeClassifier"]


class MarketRegime(str, Enum):
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"
    VOLATILE = "volatile"
    UNDEFINED = "undefined"


class KalmanFilter:
    """Scalar (1-D) Kalman filter for a random-walk level."""

    def __init__(self, process_var: float = 1e-5, measurement_var: float = 1.0) -> None:
        if process_var <= 0 or measurement_var <= 0:
            raise ValueError("variances must be > 0")
        self.q = process_var
        self.r = measurement_var
        self.value: float | None = None
        self.p = 1.0

    def update(self, measurement: float) -> float:
        """Fuse a new measurement and return the posterior level estimate."""
        if self.value is None:
            self.value = float(measurement)
            return self.value
        # Predict
        self.p += self.q
        # Update
        k = self.p / (self.p + self.r)
        self.value = self.value + k * (measurement - self.value)
        self.p = (1.0 - k) * self.p
        return self.value


class OUProcess:
    """Online Ornstein-Uhlenbeck mean/variance estimator for z-scoring."""

    def __init__(self, window: int = 50) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = window
        self._x: list[float] = []

    def update(self, value: float) -> float:
        """Push a value and return its z-score vs. the rolling mean/std."""
        self._x.append(float(value))
        if len(self._x) > self.window:
            self._x.pop(0)
        arr = np.asarray(self._x, dtype=float)
        std = arr.std()
        if std <= 1e-12:
            return 0.0
        return float((arr[-1] - arr.mean()) / std)


class RegimeClassifier:
    """
    Classify regime from Kalman residual z-score and volatility.

    Args:
        trend_z: |z| above which the market is considered trending.
        volatile_z: |z| above which the market is considered volatile.
        window: OU window for z-scoring.
    """

    def __init__(self, trend_z: float = 1.5, volatile_z: float = 3.0, window: int = 50) -> None:
        self.trend_z = trend_z
        self.volatile_z = volatile_z
        self.kf = KalmanFilter()
        self.ou = OUProcess(window=window)
        self._n = 0

    def update(self, price: float) -> tuple[MarketRegime, float]:
        """Feed a price and return ``(regime, z_score)``."""
        level = self.kf.update(price)
        z = self.ou.update(price - level)
        self._n += 1
        if self._n < self.ou.window:
            return MarketRegime.UNDEFINED, z
        if abs(z) >= self.volatile_z:
            return MarketRegime.VOLATILE, z
        if abs(z) >= self.trend_z:
            return MarketRegime.TRENDING, z
        return MarketRegime.MEAN_REVERTING, z
