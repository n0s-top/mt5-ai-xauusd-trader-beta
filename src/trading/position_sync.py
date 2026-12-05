"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/trading/position_sync.py

Local vs broker position reconciliation.

Detects drift between the bot's intended positions and the broker's actual
positions (missing / extra / quantity mismatch) so the live loop can fail
closed instead of trading on stale state.

Concept re-implemented from public MIT reference (Leviathan). No code copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["PositionDrift", "net_lots", "reconcile", "signed_volume"]

BUY = 0


def signed_volume(position_type: int, volume: float) -> float:
    """Signed volume: positive for BUY, negative for SELL."""
    return float(volume) if int(position_type) == BUY else -float(volume)


def net_lots(positions: dict[int, float]) -> float:
    """Net signed lots across tickets (values already signed)."""
    return float(sum(positions.values()))


@dataclass
class PositionDrift:
    symbol: str
    local: dict[int, float] = field(default_factory=dict)
    broker: dict[int, float] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)
    extra: list[int] = field(default_factory=list)
    mismatch: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.mismatch)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "missing": self.missing,
            "extra": self.extra,
            "mismatch": self.mismatch,
            "ok": self.ok,
            "local_net": net_lots(self.local),
            "broker_net": net_lots(self.broker),
        }


def reconcile(symbol: str, local: dict[int, float], broker: dict[int, float]) -> PositionDrift:
    """
    Compare local intended positions with broker positions.

    Args:
        symbol: Instrument name.
        local: ``{ticket: signed_lots}`` the bot believes it holds.
        broker: ``{ticket: signed_lots}`` actually reported by the broker.

    Returns:
        A :class:`PositionDrift` describing missing/extra/mismatched tickets.
    """
    drift = PositionDrift(symbol=symbol, local=dict(local), broker=dict(broker))
    drift.missing = [t for t in local if t not in broker]
    drift.extra = [t for t in broker if t not in local]
    drift.mismatch = [
        t for t in local if t in broker and abs(local[t] - broker[t]) > 1e-9
    ]
    return drift
