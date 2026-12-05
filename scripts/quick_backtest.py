"""Fast dependency-light backtest (pandas/numpy only) with realistic costs.

Reads M15 (or any) OHLCV bars and runs an EMA-crossover long/short strategy,
charging spread + slippage + commission. Useful for a quick time-saving check
before the full engine.

Usage:
    python scripts/quick_backtest.py --bars data/bars/XAUUSD_15min.parquet \
        --fast 20 --slow 50 --lots 0.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Bars not found: {path}")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def backtest(df: pd.DataFrame, fast: int, slow: int, spread: float, slippage: float,
             commission: float, contract: float, lots: float) -> dict:
    close = df["close"].astype(float)
    ema_f = close.ewm(span=fast, adjust=False).mean()
    ema_s = close.ewm(span=slow, adjust=False).mean()
    pos = np.where(ema_f > ema_s, 1.0, -1.0)
    pos = pd.Series(pos, index=df.index).shift(1).fillna(0.0)  # act next bar

    ret = close.pct_change().fillna(0.0)
    gross = (pos * ret * lots * contract).sum()

    changes = pos.diff().abs().fillna(pos.abs())
    cost_per = (spread / 2 + slippage) * lots * contract + commission
    costs = (changes * cost_per).sum()

    equity = (pos * ret * lots * contract).cumsum()
    peak = equity.cummax()
    dd = (peak - equity).max()
    pnl = pd.Series(pos * ret * lots * contract - changes * cost_per)
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    pf = wins / losses if losses > 0 else float("inf")
    sharpe = pnl.mean() / pnl.std() * np.sqrt(len(pnl)) if pnl.std() > 0 else 0.0

    return {
        "bars": len(df),
        "trades": int(changes.gt(0).sum()),
        "net_pnl": gross - costs,
        "profit_factor": pf,
        "max_drawdown": dd,
        "sharpe": sharpe,
        "win_rate": (pnl > 0).mean(),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bars", required=True)
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--spread", type=float, default=0.4)
    p.add_argument("--slippage", type=float, default=0.1)
    p.add_argument("--commission", type=float, default=7.0)
    p.add_argument("--contract", type=float, default=100.0)
    p.add_argument("--lots", type=float, default=0.1)
    args = p.parse_args(argv)

    df = _load(Path(args.bars))
    if "close" not in df.columns:
        raise SystemExit("Bars missing 'close' column")
    stats = backtest(df, args.fast, args.slow, args.spread, args.slippage,
                     args.commission, args.contract, args.lots)
    for k, v in stats.items():
        print(f"{k:16}: {v:.4f}" if isinstance(v, float) else f"{k:16}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
