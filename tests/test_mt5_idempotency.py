"""Tests for MT5 order idempotency helpers (import-safe)."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict

import pytest

pytest.importorskip("structlog")
pytest.importorskip("nest_asyncio")

from src.core.constants import SignalDirection
from src.core.schemas import TradeSignal
from src.trading.mt5_connector import MT5Connector


def _connector() -> MT5Connector:
    conn = object.__new__(MT5Connector)
    conn._recent_orders = OrderedDict()
    conn._order_lock = threading.Lock()
    conn._idempotency_ttl = 300.0
    return conn


def _signal() -> TradeSignal:
    return TradeSignal(
        symbol="XAUUSD",
        direction=SignalDirection.BUY,
        entry_price=2000.0,
        stop_loss=1990.0,
        take_profit=2020.0,
        lot_size=0.1,
        algorithm="test",
        confidence=0.8,
    )


def test_order_key_is_deterministic():
    a = MT5Connector._order_key(_signal())
    b = MT5Connector._order_key(_signal())
    assert a == b and len(a) == 16


def test_remember_and_dedupe():
    conn = _connector()
    key = MT5Connector._order_key(_signal())
    assert conn._get_recent_order(key) is None
    conn._remember_order(key, 12345)
    assert conn._get_recent_order(key) == 12345


def test_idempotency_entry_expires():
    conn = _connector()
    conn._idempotency_ttl = 0.05
    key = MT5Connector._order_key(_signal())
    conn._remember_order(key, 999)
    time.sleep(0.1)
    assert conn._get_recent_order(key) is None
