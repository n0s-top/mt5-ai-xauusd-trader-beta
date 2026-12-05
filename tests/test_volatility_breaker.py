"""Tests for the volatility circuit breaker."""

from __future__ import annotations

from src.trading.volatility_breaker import VolatilityBreaker, VolatilityState


def _feed(breaker: VolatilityBreaker, values: list[float]) -> VolatilityState:
    state = VolatilityState.NORMAL
    for v in values:
        state = breaker.update(v)
    return state


def test_normal_when_stable():
    breaker = VolatilityBreaker()
    assert _feed(breaker, [10.0] * 12) == VolatilityState.NORMAL
    assert breaker.is_trading_allowed() is True
    assert breaker.risk_multiplier() == 1.0


def test_high_on_moderate_spike():
    breaker = VolatilityBreaker()
    # 9x10 then 20 -> ratio 20/11 = 1.81 -> HIGH
    state = _feed(breaker, [10.0] * 9 + [20.0])
    assert state == VolatilityState.HIGH
    assert breaker.risk_multiplier() == 0.5


def test_extreme_blocks_entries():
    breaker = VolatilityBreaker()
    # 9x10 then 30 -> ratio 30/12 = 2.5 -> EXTREME
    state = _feed(breaker, [10.0] * 9 + [30.0])
    assert state == VolatilityState.EXTREME
    assert breaker.is_trading_allowed() is False


def test_halt_on_extreme_spike():
    breaker = VolatilityBreaker()
    # 9x10 then 40 -> ratio 40/13 = 3.07 -> HALT
    state = _feed(breaker, [10.0] * 9 + [40.0])
    assert state == VolatilityState.HALT
    assert breaker.risk_multiplier() == 0.0


def test_insufficient_history_is_normal():
    breaker = VolatilityBreaker(min_history=10)
    assert breaker.update(999.0) == VolatilityState.NORMAL
