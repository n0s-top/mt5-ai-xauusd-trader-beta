"""Tests for local/broker position reconciliation."""

from __future__ import annotations

from src.trading.position_sync import net_lots, reconcile, signed_volume


def test_signed_volume():
    assert signed_volume(0, 0.5) == 0.5
    assert signed_volume(1, 0.5) == -0.5


def test_net_lots():
    assert net_lots({1: 0.5, 2: -0.3}) == 0.2


def test_reconcile_ok():
    local = {1: 0.5}
    broker = {1: 0.5}
    d = reconcile("XAUUSDc", local, broker)
    assert d.ok is True


def test_reconcile_missing_extra_mismatch():
    local = {1: 0.5, 2: 0.3}
    broker = {1: 0.5, 3: 0.2}
    d = reconcile("XAUUSDc", local, broker)
    assert d.missing == [2]
    assert d.extra == [3]
    assert d.ok is False


def test_reconcile_mismatch_quantity():
    d = reconcile("XAUUSDc", {1: 0.5}, {1: 0.4})
    assert d.mismatch == [1]
    assert d.ok is False
