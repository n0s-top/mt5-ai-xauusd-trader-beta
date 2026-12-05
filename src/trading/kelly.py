"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/trading/kelly.py

Fractional Kelly position sizing.

Kelly maximizes long-run log-growth but is notoriously aggressive and sensitive
to estimation error, so this implementation uses a FRACTIONAL Kelly (default
0.5x) and a hard cap on the risk fraction per trade.

Concept re-implemented from public MIT reference (Quant_Trading). No code copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

__all__ = ["KellySizer"]


class KellySizer:
    """
    Fractional-Kelly risk sizing.

    Args:
        fraction: Fraction of full Kelly to use (0..1). Default 0.5.
        cap: Maximum risk fraction of equity per trade (0..1). Default 0.02.
    """

    def __init__(self, fraction: float = 0.5, cap: float = 0.02) -> None:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        if not 0.0 < cap <= 1.0:
            raise ValueError("cap must be in (0, 1]")
        self.fraction = fraction
        self.cap = cap

    def full_kelly(self, win_rate: float, win_loss_ratio: float) -> float:
        """
        Full Kelly fraction ``f* = W - (1 - W) / R``.

        Args:
            win_rate: Probability of a winning trade in [0, 1].
            win_loss_ratio: Average win divided by average loss (> 0).

        Returns:
            The raw Kelly fraction (may be negative -> no edge).
        """
        if not 0.0 <= win_rate <= 1.0:
            raise ValueError("win_rate must be in [0, 1]")
        if win_loss_ratio <= 0:
            raise ValueError("win_loss_ratio must be > 0")
        return win_rate - (1.0 - win_rate) / win_loss_ratio

    def risk_fraction(self, win_rate: float, win_loss_ratio: float) -> float:
        """Fractional Kelly, floored at 0 and capped at ``self.cap``."""
        kelly = self.full_kelly(win_rate, win_loss_ratio)
        if kelly <= 0:
            return 0.0
        return min(self.cap, kelly * self.fraction)

    def risk_amount(self, equity: float, win_rate: float, win_loss_ratio: float) -> float:
        """Dollar risk budget for the next trade."""
        return max(0.0, equity) * self.risk_fraction(win_rate, win_loss_ratio)
