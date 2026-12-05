"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/strategies/smc.py

Smart Money Concepts (SMC) structure detector.

Detects the three core SMC primitives on OHLC data:
  - Fair Value Gap (FVG): 3-candle imbalance.
  - Break of Structure (BOS): close beyond the prior swing.
  - Order Block (OB): last opposing candle before an impulsive move.

These are structure signals (not standalone entries) meant to confirm or
filter AI-generated setups.

Concept re-implemented from public MIT references (XAU-Trading-Bot, Quant_Trading).
No third-party code is copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["OrderBlock", "SMCAnalyzer", "SMCSignal"]


@dataclass(frozen=True)
class SMCSignal:
    has_bull_fvg: bool = False
    has_bear_fvg: bool = False
    bos_up: bool = False
    bos_down: bool = False
    order_blocks: list["OrderBlock"] = field(default_factory=list)


@dataclass(frozen=True)
class OrderBlock:
    index: int
    bullish: bool
    high: float
    low: float


class SMCAnalyzer:
    """
    Stateless SMC detector over a numpy OHLC array.

    Args:
        swing: Lookback for the prior swing high/low used by BOS.
        ob_move: Minimum fractional move to qualify an order block.
    """

    def __init__(self, swing: int = 5, ob_move: float = 0.003) -> None:
        if swing < 1:
            raise ValueError("swing must be >= 1")
        self.swing = swing
        self.ob_move = ob_move

    def analyze(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> SMCSignal:
        """Return the latest SMC structure flags for the provided series."""
        if not (len(high) == len(low) == len(close)):
            raise ValueError("high/low/close length mismatch")
        if len(close) < self.swing + 3:
            return SMCSignal()

        i = len(close) - 1
        bull_fvg = low[i] > high[i - 2]
        bear_fvg = high[i] < low[i - 2]

        prior_high = float(np.max(high[i - self.swing - 1 : i]))
        prior_low = float(np.min(low[i - self.swing - 1 : i]))
        bos_up = close[i] > prior_high
        bos_down = close[i] < prior_low

        blocks: list[OrderBlock] = []
        if bos_up:
            # Last down candle before the up-move = bullish OB.
            for j in range(i - 1, max(i - self.swing - 1, 0), -1):
                if close[j] < close[j - 1]:
                    blocks.append(OrderBlock(j, True, float(high[j]), float(low[j])))
                    break
        if bos_down:
            for j in range(i - 1, max(i - self.swing - 1, 0), -1):
                if close[j] > close[j - 1]:
                    blocks.append(OrderBlock(j, False, float(high[j]), float(low[j])))
                    break

        return SMCSignal(
            has_bull_fvg=bool(bull_fvg),
            has_bear_fvg=bool(bear_fvg),
            bos_up=bool(bos_up),
            bos_down=bool(bos_down),
            order_blocks=blocks,
        )
