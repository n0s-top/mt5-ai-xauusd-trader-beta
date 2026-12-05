"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/research/tick_replay.py

Event-driven tick/bar replay simulator (approximate forward test).

Replays historical bars/ticks through a target-position series using the SAME
cost model as live (half-spread + slippage + commission) and optional intrabar
SL/TP (stop-assumed-first). This approximates a 3-6 month forward test in
seconds, without waiting for real time.

Look-ahead safety: the engine executes ``target[i]`` at the CLOSE of bar ``i``;
callers MUST pass a target that was computable from information up to bar
``i-1`` (use :func:`ema_target`, which shifts by one bar).

Author : triqbit
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["ReplayResult", "ema_target", "replay"]

BUY = 1.0
SELL = -1.0
FLAT = 0.0


@dataclass
class ReplayResult:
    bars: int = 0
    trades: int = 0
    net_pnl: float = 0.0
    gross_pnl: float = 0.0
    costs: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    max_drawdown: float = 0.0
    sharpe: float = 0.0
    equity_curve: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "bars": self.bars,
            "trades": self.trades,
            "net_pnl": self.net_pnl,
            "gross_pnl": self.gross_pnl,
            "costs": self.costs,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "expectancy": self.expectancy,
            "max_drawdown": self.max_drawdown,
            "sharpe": self.sharpe,
        }


def ema_target(close: np.ndarray, fast: int = 20, slow: int = 50) -> np.ndarray:
    """EMA-crossover target position, shifted 1 bar to avoid look-ahead."""
    s = pd.Series(close)
    sig = np.where(s.ewm(span=fast, adjust=False).mean() > s.ewm(span=slow, adjust=False).mean(), BUY, SELL)
    return np.concatenate([[FLAT], sig[:-1]])  # act on the NEXT bar


def replay(
    bars: pd.DataFrame,
    target: np.ndarray,
    lots: float = 0.1,
    spread: float = 0.4,
    slippage: float = 0.1,
    commission: float = 7.0,
    contract: float = 100.0,
    price_col: str = "close",
    stop_loss: np.ndarray | None = None,
    take_profit: np.ndarray | None = None,
) -> ReplayResult:
    """
    Replay ``target`` positions over ``bars`` with realistic costs.

    Args:
        bars: DataFrame with at least ``price_col`` (and high/low for intrabar).
        target: Desired position per bar in {-1, 0, 1}, already look-ahead-safe.
        lots: Lot size per trade.
        spread: Full spread in price units.
        slippage: Adverse slippage per fill.
        commission: Commission per lot (per fill).
        contract: Contract size (points per lot).
        price_col: Column used for fills.
        stop_loss: Optional per-bar stop price (absolute).
        take_profit: Optional per-bar take-profit price (absolute).

    Returns:
        A :class:`ReplayResult`.
    """
    close = bars[price_col].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float) if "high" in bars.columns else close
    low = bars["low"].to_numpy(dtype=float) if "low" in bars.columns else close
    n = len(close)
    target = np.asarray(target, dtype=float)
    if target.shape[0] != n:
        raise ValueError("target length must match bars")

    adverse = spread / 2 + slippage
    cost_per_fill = adverse * lots * contract + lots * commission

    pos = 0.0
    entry_price = 0.0
    gross = 0.0
    costs = 0.0
    equity = 0.0
    curve: list[float] = []
    trade_pnls: list[float] = []

    def close_pos(exit_price: float) -> None:
        nonlocal pos, gross, costs, equity
        pnl = (exit_price - entry_price) * pos * lots * contract
        gross += pnl
        costs += cost_per_fill
        equity += pnl - cost_per_fill
        trade_pnls.append(pnl - cost_per_fill)
        pos = 0.0

    for i in range(n):
        # Intrabar protective exits (stop assumed to fill first).
        if pos != 0.0:
            hit = False
            if stop_loss is not None and not np.isnan(stop_loss[i]) and (
                (pos > 0 and low[i] <= stop_loss[i]) or (pos < 0 and high[i] >= stop_loss[i])
            ):
                close_pos(stop_loss[i])
                hit = True
            if not hit and take_profit is not None and not np.isnan(take_profit[i]) and (
                (pos > 0 and high[i] >= take_profit[i]) or (pos < 0 and low[i] <= take_profit[i])
            ):
                close_pos(take_profit[i])

        # Execute target at this bar's close.
        desired = target[i]
        if desired != pos:
            if pos != 0.0:
                close_pos(close[i])
            if desired != 0.0:
                pos = desired
                entry_price = close[i] + pos * adverse
                costs += cost_per_fill
                equity -= cost_per_fill
        curve.append(equity)

    if pos != 0.0:
        close_pos(close[-1])

    wins = [p for p in trade_pnls if p > 0]
    losses = [-p for p in trade_pnls if p < 0]
    pf = (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0)
    curve_arr = np.asarray(curve, dtype=float)
    peak = np.maximum.accumulate(curve_arr) if curve_arr.size else curve_arr
    dd = float((peak - curve_arr).max()) if curve_arr.size else 0.0
    std = np.std(trade_pnls) if len(trade_pnls) > 1 else 0.0
    sharpe = float(np.mean(trade_pnls) / std * np.sqrt(len(trade_pnls))) if std > 0 else 0.0

    return ReplayResult(
        bars=n,
        trades=len(trade_pnls),
        net_pnl=gross - costs,
        gross_pnl=gross,
        costs=costs,
        win_rate=float(np.mean([p > 0 for p in trade_pnls])) if trade_pnls else 0.0,
        profit_factor=pf,
        expectancy=float(np.mean(trade_pnls)) if trade_pnls else 0.0,
        max_drawdown=dd,
        sharpe=sharpe,
        equity_curve=curve,
    )
