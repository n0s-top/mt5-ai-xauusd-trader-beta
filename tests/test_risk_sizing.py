"""Tests for risk-based position sizing (never exceed the risk budget)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from src.trading.risk_engine import RiskEngine


def _cfg(**over) -> SimpleNamespace:
    base = {
        "risk_per_trade": 0.01,
        "max_position_size_pct": 0.10,
        "min_lot_size": 0.01,
        "volatility_extreme_threshold": 3.0,
        "volatility_very_high_threshold": 2.0,
        "volatility_high_threshold": 1.5,
    }
    base.update(over)
    return SimpleNamespace(**base)


def _market(atr: float = 10.0, close: float = 2000.0, n: int = 30) -> pd.DataFrame:
    return pd.DataFrame({"atr": [atr] * n, "close": [close] * n})


def test_size_capped_by_max_notional():
    engine = RiskEngine(_cfg(), account_balance=10000.0)
    lots = engine.calculate_position_size("XAUUSD", _market())
    # max_notional = 10000*0.10 = 1000; max_lots = 1000/(2000*100)=0.005 -> rounds to 0.01
    assert lots <= 0.01


def test_rejects_when_below_min_lot_instead_of_forcing_up():
    # Tiny equity + tiny max-position -> computed size below min_lot must be rejected (0.0),
    # never forced UP to min_lot_size.
    engine = RiskEngine(
        _cfg(min_lot_size=0.10, max_position_size_pct=0.01), account_balance=1000.0
    )
    lots = engine.calculate_position_size("XAUUSD", _market())
    assert lots == 0.0


def test_contract_size_override_changes_sizing():
    e100 = RiskEngine(_cfg(), account_balance=10000.0, contract_size=100.0)
    e10 = RiskEngine(_cfg(), account_balance=10000.0, contract_size=10.0)
    lots100 = e100.calculate_position_size("XAUUSD", _market())
    lots10 = e10.calculate_position_size("XAUUSD", _market())
    # Smaller contract size -> more lots for the same risk (until capped).
    assert lots10 >= lots100


def test_extreme_volatility_halts():
    engine = RiskEngine(_cfg(), account_balance=10000.0)
    lots = engine.calculate_position_size("XAUUSD", _market(atr=100.0))
    assert lots == 0.0
