"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/trading/volatility_breaker.py

Volatility circuit breaker.

Compares the latest ATR to a rolling baseline and classifies market conditions
into normal / high / extreme / halt. Extreme volatility halts new entries;
high volatility reduces allowed risk. This complements the equity-based
drawdown breaker in RiskEngine.

Concept re-implemented from public MIT reference (Quant_Trading). No code copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from collections import deque
from enum import Enum

__all__ = ["VolatilityBreaker", "VolatilityState"]


class VolatilityState(str, Enum):
    NORMAL = "normal"
    HIGH = "high"
    EXTREME = "extreme"
    HALT = "halt"


class VolatilityBreaker:
    """
    Rolling ATR regime classifier.

    Args:
        lookback: Baseline window length.
        high_mult: ATR/baseline ratio above which risk is reduced.
        extreme_mult: Ratio above which entries are blocked.
        halt_mult: Ratio above which trading fully halts.
        min_history: Minimum samples before classification is meaningful.
    """

    def __init__(
        self,
        lookback: int = 20,
        high_mult: float = 1.5,
        extreme_mult: float = 2.5,
        halt_mult: float = 3.0,
        min_history: int = 10,
    ) -> None:
        if lookback < 2:
            raise ValueError("lookback must be >= 2")
        self.lookback = lookback
        self.high_mult = high_mult
        self.extreme_mult = extreme_mult
        self.halt_mult = halt_mult
        self.min_history = min_history
        self._atr: deque[float] = deque(maxlen=lookback)

    def update(self, atr: float) -> "VolatilityState":
        """Push a new ATR value and return the resulting state."""
        self._atr.append(float(atr))
        return self.state()

    def state(self) -> "VolatilityState":
        """Classify the current volatility state from the rolling window."""
        if len(self._atr) < self.min_history:
            return VolatilityState.NORMAL
        current = self._atr[-1]
        baseline = sum(self._atr) / len(self._atr)
        if baseline <= 0:
            return VolatilityState.NORMAL
        ratio = current / baseline
        if ratio >= self.halt_mult:
            return VolatilityState.HALT
        if ratio >= self.extreme_mult:
            return VolatilityState.EXTREME
        if ratio >= self.high_mult:
            return VolatilityState.HIGH
        return VolatilityState.NORMAL

    def is_trading_allowed(self) -> bool:
        """Entries are allowed unless the state is HALT/EXTREME."""
        return self.state() in (VolatilityState.NORMAL, VolatilityState.HIGH)

    def risk_multiplier(self) -> float:
        """Risk scaling by state (1.0 / 0.5 / 0.0)."""
        return {
            VolatilityState.NORMAL: 1.0,
            VolatilityState.HIGH: 0.5,
            VolatilityState.EXTREME: 0.0,
            VolatilityState.HALT: 0.0,
        }[self.state()]
