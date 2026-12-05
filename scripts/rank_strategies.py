"""Rank multiple strategies by net Profit Factor after realistic costs.

Usage:
    python scripts/rank_strategies.py --bars data/dataset/GC=F_1h_15min.parquet \
        --spread 0.4 --slippage 0.1 --commission 7.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.trend_regime import trend_regime_target

BUY, SELL = 1.0, -1.0


def _shift(t: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], t[:-1]])


def _ema(close, fast, slow):
    s = pd.Series(close)
    return _shift(np.where(s.ewm(span=fast, adjust=False).mean() > s.ewm(span=slow, adjust=False).mean(), BUY, SELL))


def _bollinger(close, n=20, k=2.0):
    s = pd.Series(close)
    ma = s.rolling(n).mean()
    up = ma + k * s.rolling(n).std()
    pos = np.where(s > up, BUY, np.where(s < ma, 0.0, np.nan))
    pos = pd.Series(pos).ffill().fillna(0.0).to_numpy()
    return _shift(pos)


def _rsi(close, n=2, up=200):
    s = pd.Series(close)
    d = s.diff()
    rsi = 100 - 100 / (1 + d.clip(lower=0).rolling(n).mean() / -d.clip(upper=0).rolling(n).mean())
    trend = s > s.ewm(span=up, adjust=False).mean()
    return _shift(np.where((rsi < 10) & trend, BUY, 0.0))


def _donchian(high, low, entry=20, exit_n=10):
    h = pd.Series(high)
    lo = pd.Series(low)
    upper = h.rolling(entry).max().shift(1)
    lower = lo.rolling(exit_n).min().shift(1)
    pos = np.where(h > upper, BUY, np.where(lo < lower, SELL, np.nan))
    pos = pd.Series(pos).ffill().fillna(0.0).to_numpy()
    return _shift(pos)


def _tsmom(close, lookback=252):
    s = pd.Series(close)
    return _shift(np.where(s > s.shift(lookback), BUY, 0.0))


def _ma(close, n=200):
    s = pd.Series(close)
    return _shift(np.where(s > s.rolling(n).mean(), BUY, 0.0))


def _evaluate(target, ret, cost_per):
    changes = np.abs(np.diff(np.concatenate([[0.0], target])))
    pnl = target * ret - changes * cost_per
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    pf = wins / losses if losses > 0 else (float("inf") if wins > 0 else 0.0)
    std = pnl.std(ddof=1)
    sharpe = float(pnl.mean() / std * np.sqrt(len(pnl))) if std > 0 else 0.0
    return {"pf": pf, "sharpe": sharpe, "trades": int((changes > 0).sum()), "net": float(pnl.sum())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bars", required=True)
    p.add_argument("--spread", type=float, default=0.4)
    p.add_argument("--slippage", type=float, default=0.1)
    p.add_argument("--commission", type=float, default=7.0)
    p.add_argument("--contract", type=float, default=100.0)
    p.add_argument("--lots", type=float, default=0.1)
    args = p.parse_args(argv)

    path = Path(args.bars)
    bars = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    close = bars["close"].to_numpy(float)
    high = bars["high"].to_numpy(float) if "high" in bars.columns else close
    low = bars["low"].to_numpy(float) if "low" in bars.columns else close
    ret = pd.Series(close).pct_change().fillna(0.0).to_numpy()
    cost_per = (args.spread / 2 + args.slippage) * args.lots * args.contract + args.lots * args.commission

    strategies = {
        "EMA10/40": _ema(close, 10, 40),
        "EMA20/50": _ema(close, 20, 50),
        "EMA50/200": _ema(close, 50, 200),
        "Bollinger": _bollinger(close),
        "RSI2-pullback": _rsi(close),
        "TrendRegime": trend_regime_target(close, close, close, periods=252),
        "Donchian20/10": _donchian(high, low, 20, 10),
        "TSMOM-12M": _tsmom(close, 252),
        "MA200": _ma(close, 200),
    }

    rows = []
    for name, tgt in strategies.items():
        m = _evaluate(tgt, ret, cost_per)
        m["name"] = name
        rows.append(m)
    df = pd.DataFrame(rows).sort_values("pf", ascending=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
