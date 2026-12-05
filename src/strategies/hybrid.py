"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/strategies/hybrid.py

Hybrid multi-timeframe signal engine (M15 trend + M5 structure + M1 entry).

Fuses three independent timeframe signals into one decision with a confidence
score (agreement-based). Optionally blends a trained AI ensemble vote when a
model is supplied; otherwise it uses the technical fallback so the engine is
always usable. Trades are only taken when confidence >= ``min_confidence``.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategies.trend_regime import trend_regime_target

__all__ = ["HybridDecision", "HybridSignalEngine"]

BUY, SELL, HOLD = 1, -1, 0


@dataclass(frozen=True)
class HybridDecision:
    direction: int
    confidence: float
    votes: dict[str, int]


class HybridSignalEngine:
    """
    Fuse M15/M5/M1 signals (+ optional ensemble) into a calibrated decision.

    Args:
        fast/slow: EMA lengths for structure/entry.
        min_confidence: Minimum agreement to act (0..1).
        ensemble: Optional model with ``predict(features) -> ModelSignal``.
    """

    def __init__(
        self,
        fast: int = 20,
        slow: int = 50,
        min_confidence: float = 0.6,
        ensemble=None,
    ) -> None:
        self.fast = fast
        self.slow = slow
        self.min_confidence = min_confidence
        self.ensemble = ensemble

    @staticmethod
    def _ema_signal(close: np.ndarray, fast: int, slow: int) -> int:
        s = pd.Series(close)
        return BUY if s.ewm(span=fast, adjust=False).mean().iloc[-1] > s.ewm(span=slow, adjust=False).mean().iloc[-1] else SELL

    def decide(self, m15: pd.DataFrame, m5: pd.DataFrame, m1: pd.DataFrame) -> HybridDecision:
        """Return a fused decision from the three timeframe frames."""
        votes: dict[str, int] = {}

        # M15: dominant trend (long-only trend regime -> BUY or HOLD).
        t15 = trend_regime_target(
            m15["close"].to_numpy(float), m15["high"].to_numpy(float),
            m15["low"].to_numpy(float), fast=self.fast, slow=self.slow,
            trend_win=max(self.slow * 4, 200), periods=252,
        )[-1]
        votes["M15"] = BUY if t15 > 0.5 else HOLD

        # M5: structure (fast vs slow EMA).
        votes["M5"] = self._ema_signal(m5["close"].to_numpy(float), self.fast, self.slow)

        # M1: entry momentum (last close vs previous).
        c1 = m1["close"].to_numpy(float)
        votes["M1"] = BUY if c1[-1] > c1[-2] else SELL

        # Optional AI ensemble vote.
        if self.ensemble is not None:
            try:
                sig = self.ensemble.predict(m1.iloc[[-1]].to_numpy(float))
                votes["AI"] = BUY if int(sig.direction) > 0 else (SELL if int(sig.direction) < 0 else HOLD)
            except Exception:
                pass

        # Agreement: fraction of non-HOLD votes matching the majority direction.
        active = [v for v in votes.values() if v != HOLD]
        if not active:
            return HybridDecision(HOLD, 0.0, votes)
        majority = BUY if sum(active) >= 0 else SELL
        agreement = sum(1 for v in active if v == majority) / len(active)
        return HybridDecision(majority, float(agreement), votes)

    def should_trade(self, decision: HybridDecision) -> bool:
        return decision.direction != HOLD and decision.confidence >= self.min_confidence
