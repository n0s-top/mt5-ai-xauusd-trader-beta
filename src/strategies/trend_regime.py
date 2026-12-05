"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/strategies/trend_regime.py

Regime-aware trend strategy (long-only, volatility-targeted).

Evidence-backed core (arXiv 2511.08571; Tessera gold backtests): a smoothed
trend filter with volatility targeting and ATR risk control produces durable
out-of-sample behaviour, while long-only gold benefits from the long-term
uptrend. This strategy is deliberately simple and rule-based (no per-fold
fitting), so walk-forward evaluation measures OOS behaviour directly.

Signal: go long only when the fast EMA is above the slow EMA AND price holds
above a long trend EMA; otherwise stay flat. Position is scaled by a
volatility target (capped leverage) and shifted one bar to avoid look-ahead.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["trend_regime_target"]


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def trend_regime_target(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    fast: int = 20,
    slow: int = 50,
    trend_win: int = 200,
    vol_target: float = 0.15,
    vol_window: int = 24,
    max_leverage: float = 2.0,
    periods: int = 252,
) -> np.ndarray:
    """
    Compute a look-ahead-safe long-only target position series.

    Args:
        close/high/low: OHLC arrays.
        fast/slow: EMA lengths for the trend signal.
        trend_win: Long EMA length for the regime filter.
        vol_target: Annualized volatility target (e.g. 0.15 = 15%).
        vol_window: Window for realized volatility.
        max_leverage: Cap on position scale.
        periods: Annualization factor for volatility.

    Returns:
        Target position per bar (already shifted by one bar).
    """
    c = pd.Series(close, dtype=float)

    ema_f = c.ewm(span=fast, adjust=False).mean()
    ema_s = c.ewm(span=slow, adjust=False).mean()
    ema_t = c.ewm(span=trend_win, adjust=False).mean()

    # Long-only trend regime: fast above slow AND price above long trend.
    raw = ((ema_f > ema_s) & (c > ema_t)).astype(float)

    # Volatility targeting.
    ret = c.pct_change()
    vol = ret.rolling(vol_window).std() * np.sqrt(periods)
    scale = (vol_target / vol.replace(0.0, np.nan)).clip(upper=max_leverage).fillna(0.0)

    target = (raw * scale).to_numpy()
    # Shift one bar: act on the NEXT bar (no look-ahead).
    return np.concatenate([[0.0], target[:-1]])


def atr_stop_series(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, n: int = 14, mult: float = 2.0
) -> np.ndarray:
    """Per-bar ATR-based stop distance (absolute price)."""
    atr = _atr(pd.Series(high), pd.Series(low), pd.Series(close), n)
    return (atr * mult).fillna(0.0).to_numpy()
