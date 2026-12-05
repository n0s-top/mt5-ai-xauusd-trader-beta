"""Replay historical bars through the live cost model (approximate forward test).

Usage:
    python scripts/replay_ticks.py --bars data/bars/XAUUSD_15min.parquet \
        --fast 20 --slow 50 --lots 0.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.research.tick_replay import ema_target, replay


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bars", required=True)
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--lots", type=float, default=0.1)
    p.add_argument("--spread", type=float, default=0.4)
    p.add_argument("--slippage", type=float, default=0.1)
    p.add_argument("--commission", type=float, default=7.0)
    p.add_argument("--contract", type=float, default=100.0)
    args = p.parse_args(argv)

    path = Path(args.bars)
    if not path.exists():
        raise SystemExit(f"Bars not found: {path}")
    bars = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "close" not in bars.columns:
        raise SystemExit("Bars missing 'close'")

    target = ema_target(bars["close"].to_numpy(dtype=float), args.fast, args.slow)
    res = replay(
        bars, target, lots=args.lots, spread=args.spread, slippage=args.slippage,
        commission=args.commission, contract=args.contract,
    )
    for k, v in res.to_dict().items():
        print(f"{k:14}: {v:.4f}" if isinstance(v, float) else f"{k:14}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
