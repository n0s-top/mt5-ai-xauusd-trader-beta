"""Tests for fractional-Kelly sizing."""

from __future__ import annotations

import pytest

from src.trading.kelly import KellySizer


def test_full_kelly_formula():
    ks = KellySizer(fraction=1.0, cap=1.0)
    # f* = 0.6 - 0.4/2.0 = 0.4
    assert ks.full_kelly(0.6, 2.0) == pytest.approx(0.4)


def test_fractional_kelly_scales():
    full = KellySizer(fraction=1.0, cap=1.0).risk_fraction(0.6, 2.0)
    half = KellySizer(fraction=0.5, cap=1.0).risk_fraction(0.6, 2.0)
    assert half == pytest.approx(full * 0.5)


def test_cap_enforced():
    ks = KellySizer(fraction=1.0, cap=0.02)
    assert ks.risk_fraction(0.9, 5.0) == pytest.approx(0.02)


def test_negative_edge_is_zero():
    ks = KellySizer()
    assert ks.risk_fraction(0.4, 1.0) == 0.0
    assert ks.risk_amount(10000.0, 0.4, 1.0) == 0.0


def test_risk_amount():
    ks = KellySizer(fraction=0.5, cap=0.02)
    # full kelly 0.4 -> half 0.2 -> capped 0.02 -> 2% of 10000
    assert ks.risk_amount(10000.0, 0.6, 2.0) == pytest.approx(200.0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        KellySizer(fraction=2.0)
    with pytest.raises(ValueError):
        KellySizer().full_kelly(1.5, 2.0)
