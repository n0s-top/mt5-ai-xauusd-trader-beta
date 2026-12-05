"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/trading/fill_model.py

Realistic order fill / cost model shared by research and backtests.

Turns a mid price and a side into an actual fill (mid +/- half-spread +/-
slippage) and computes net PnL after commission. Keeps "what you backtest" and
"what you trade" consistent.

Concept re-implemented from public MIT reference (Quant_Trading). No code copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FillModel", "FillResult"]

BUY = 1
SELL = -1


@dataclass(frozen=True)
class FillResult:
    price: float
    slippage_cost: float
    commission: float


class FillModel:
    """
    Deterministic fill model.

    Args:
        spread: Full bid/ask spread in price units.
        slippage: Adverse slippage per fill in price units.
        commission_per_lot: Commission charged per lot (round turn).
        contract_size: Points per lot (XAUUSD = 100).
    """

    def __init__(
        self,
        spread: float = 0.0,
        slippage: float = 0.0,
        commission_per_lot: float = 0.0,
        contract_size: float = 100.0,
    ) -> None:
        self.spread = spread
        self.slippage = slippage
        self.commission_per_lot = commission_per_lot
        self.contract_size = contract_size

    def fill(self, side: int, mid_price: float, lots: float) -> FillResult:
        """Compute the actual fill price and costs for a market order."""
        if side not in (BUY, SELL):
            raise ValueError("side must be BUY(1) or SELL(-1)")
        adverse = self.spread / 2 + self.slippage
        price = mid_price + side * adverse
        slippage_cost = (self.spread / 2 + self.slippage) * lots * self.contract_size
        commission = lots * self.commission_per_lot
        return FillResult(price=price, slippage_cost=slippage_cost, commission=commission)

    def pnl(self, side: int, entry_mid: float, exit_mid: float, lots: float) -> float:
        """Net PnL of a round-turn trade after spread, slippage and commission."""
        entry = self.fill(side, entry_mid, lots)
        exit_ = self.fill(-side, exit_mid, lots)
        gross = (exit_.price - entry.price) * side * lots * self.contract_size
        return gross - entry.commission - exit_.commission
