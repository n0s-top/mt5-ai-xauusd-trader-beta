"""Live terminal monitor for the MT5 bot (read-only).

Shows account, open positions, and the symbol tick/spread, refreshed in place.
Never places orders.

Usage:
    python scripts/monitor_live.py --symbol XAUUSDc            # refresh loop
    python scripts/monitor_live.py --symbol XAUUSDc --once     # single snapshot
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone

try:
    import MetaTrader5 as mt5
except ImportError:
    sys.exit(
        "MetaTrader5 package is required (Windows only).\n"
        "Install it in the SAME Python you run this script:\n"
        "    python -m pip install MetaTrader5\n"
        "Then run:  python scripts/monitor_live.py --symbol XAUUSDc"
    )

BUY = 0


def _snapshot(symbol: str) -> str:
    acc = mt5.account_info()
    tick = mt5.symbol_info_tick(symbol)
    positions = mt5.positions_get(symbol=symbol) or []
    lines = []
    lines.append(f"=== MT5 Live Monitor | {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC ===")
    if acc:
        lines.append(
            f"Account {acc.login} | {acc.company} | {acc.server} | ccy={acc.currency}\n"
            f"Balance {acc.balance:.2f} | Equity {acc.equity:.2f} "
            f"| Margin {acc.margin:.2f} | Free {acc.margin_free:.2f} | Profit {acc.profit:.2f}"
        )
    else:
        lines.append("Account: unavailable (not connected)")
    if tick:
        spread = tick.ask - tick.bid
        lines.append(f"\n{symbol}: bid={tick.bid:.3f} ask={tick.ask:.3f} spread={spread:.3f}")
    else:
        lines.append(f"\n{symbol}: no tick")

    lines.append(f"\nOpen positions ({len(positions)}):")
    if not positions:
        lines.append("  (none)")
    for p in positions:
        side = "BUY " if p.type == BUY else "SELL"
        lines.append(
            f"  #{p.ticket} {side} {p.volume:.2f} @ {p.price_open:.3f} "
            f"| cur {p.price_current:.3f} | P/L {p.profit:.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="XAUUSDc")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)

    if not mt5.initialize():
        print(f"MT5 initialize failed: {mt5.last_error()}", file=sys.stderr)
        return 1
    try:
        if args.once:
            print(_snapshot(args.symbol))
            return 0
        try:
            while True:
                os.system("cls" if os.name == "nt" else "clear")
                print(_snapshot(args.symbol))
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())
