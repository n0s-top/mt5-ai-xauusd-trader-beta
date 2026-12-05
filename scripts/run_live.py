"""Real-time trading loop (dry-run by default; real orders need --execute --confirm-live).

Usage:
    python scripts/run_live.py --symbol XAUUSDc --timeframe M1          # dry-run
    python scripts/run_live.py --symbol XAUUSDc --execute --confirm-live # REAL
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from src.data.live_stream import MT5LiveStream
from src.strategies.trend_regime import trend_regime_target

BUY, SELL = 1, -1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="XAUUSDc")
    p.add_argument("--timeframe", default="M1", choices=["M1", "M5", "M15"])
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--poll", type=float, default=1.0)
    p.add_argument("--execute", action="store_true", help="Send real orders")
    p.add_argument("--confirm-live", action="store_true", help="Required with --execute")
    args = p.parse_args(argv)

    if args.execute and not args.confirm_live:
        raise SystemExit("Refusing to trade: pass --confirm-live with --execute")

    connector = None
    if args.execute:
        from src.trading.mt5_connector import MT5Connector

        connector = MT5Connector(use_metaapi=False)

    stream = MT5LiveStream(args.symbol, args.timeframe, poll=args.poll)
    closes: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    position = 0

    print(f"Live loop started | symbol={args.symbol} tf={args.timeframe} "
          f"execute={args.execute}")
    try:
        for bars in stream:
            for b in bars:
                closes.append(float(b["close"]))
                highs.append(float(b["high"]))
                lows.append(float(b["low"]))
            if len(closes) < args.warmup:
                continue
            c = np.asarray(closes[-args.warmup :])
            h = np.asarray(highs[-args.warmup :])
            lo = np.asarray(lows[-args.warmup :])
            target = trend_regime_target(c, h, lo, fast=args.fast, slow=args.slow,
                                         trend_win=max(args.slow * 4, 200),
                                         periods=252)[-1]
            desired = BUY if target > 0.5 else 0
            if desired != position:
                print(f"SIGNAL {desired} (was {position}) @ {bars[-1]['time']}")
                if connector is not None and desired != 0:
                    from src.core.constants import SignalDirection
                    from src.core.schemas import TradeSignal

                    sig = TradeSignal(
                        symbol=args.symbol,
                        direction=SignalDirection.BUY if desired > 0 else SignalDirection.SELL,
                        entry_price=float(bars[-1]["close"]),
                        stop_loss=float(bars[-1]["close"] - 2 * np.mean(h - lo)),
                        take_profit=float(bars[-1]["close"] + 4 * np.mean(h - lo)),
                        lot_size=0.01,
                        algorithm="live_trend",
                        confidence=float(target),
                    )
                    try:
                        ticket = connector.place_order(sig)
                        print(f"ORDER sent ticket={ticket}")
                    except Exception as exc:
                        print(f"ORDER failed: {exc}")
                position = desired
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        stream.stop()
        if connector is not None:
            connector.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
