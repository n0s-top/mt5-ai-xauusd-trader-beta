"""Professional live terminal monitor for the MT5 bot (read-only).

Panels: account, BUY/SELL signal (M15/M5/M1 consensus + confidence), open
positions, and the symbol tick/spread. Never places orders.

Usage:
    python scripts/monitor_live.py --symbol XAUUSDc
    python scripts/monitor_live.py --symbol XAUUSDc --once
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from datetime import datetime, timezone

try:
    import MetaTrader5 as mt5
except ImportError:
    sys.exit(
        "MetaTrader5 package is required (Windows only).\n"
        "Install:  python -m pip install MetaTrader5"
    )

# ANSI colors
G = "\033[92m"   # green
R = "\033[91m"   # red
Y = "\033[93m"   # yellow
C = "\033[96m"   # cyan
B = "\033[1m"    # bold
X = "\033[0m"    # reset

BUY, SELL, HOLD = 1, -1, 0
TF = {"M15": mt5.TIMEFRAME_M15, "M5": mt5.TIMEFRAME_M5, "M1": mt5.TIMEFRAME_M1}


def _ema(vals: list[float], n: int) -> float:
    if not vals:
        return 0.0
    k = 2.0 / (n + 1)
    e = vals[0]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
    return e


def _closes(symbol: str, tf: str, n: int = 60) -> list[float]:
    rates = mt5.copy_rates_from_pos(symbol, TF[tf], 0, n)
    if rates is None or len(rates) < 2:
        return []
    return [float(r[4]) for r in rates[:-1]]  # drop the forming (unclosed) bar


def _atr(symbol: str, n: int = 14) -> float:
    rates = mt5.copy_rates_from_pos(symbol, TF["M1"], 0, n + 1)
    if rates is None or len(rates) < 2:
        return 0.0
    trs: list[float] = []
    prev_close = None
    for row in rates:
        h, lo, c = float(row[1]), float(row[2]), float(row[4])
        tr = (h - lo) if prev_close is None else max(h - lo, abs(h - prev_close), abs(lo - prev_close))
        trs.append(tr)
        prev_close = c
    return sum(trs[-n:]) / len(trs[-n:]) if trs else 0.0


def _forecast(symbol: str, direction: int, atr: float) -> tuple[float, float, float]:
    tick = mt5.symbol_info_tick(symbol)
    entry = (tick.ask if direction > 0 else tick.bid) if tick else 0.0
    if direction > 0:
        return entry, entry + 4 * atr, entry - 2 * atr
    return entry, entry - 4 * atr, entry + 2 * atr


def _signal(symbol: str, fast: int = 20, slow: int = 50) -> tuple[int, float, dict]:
    votes: dict[str, int] = {}
    for tf in ("M15", "M5", "M1"):
        c = _closes(symbol, tf)
        votes[tf] = BUY if len(c) > slow and _ema(c, fast) > _ema(c, slow) else SELL
    active = [v for v in votes.values() if v != HOLD]
    if not active:
        return HOLD, 0.0, votes
    majority = BUY if sum(active) >= 0 else SELL
    conf = sum(1 for v in active if v == majority) / len(active)
    return majority, conf, votes


def _arrow(direction: int) -> str:
    return "▲ BUY" if direction > 0 else "▼ SELL"


def _color(direction: int) -> str:
    return G if direction > 0 else R


def _snapshot(symbol: str, fast: int, slow: int) -> str:
    acc = mt5.account_info()
    tick = mt5.symbol_info_tick(symbol)
    positions = mt5.positions_get(symbol=symbol) or []
    direction, conf, votes = _signal(symbol, fast, slow)

    out = [f"{C}{B}=== MT5 LIVE MONITOR  |  {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC ==={X}"]

    # Signal panel
    col = _color(direction)
    out.append("")
    out.append(f"{B}┌─ SIGNAL ─────────────────────────────────────────────┐{X}")
    out.append(f"{B}│{X}  {col}{B}{_arrow(direction):<10}{X}  {B}confidence {conf*100:5.1f}%{X}       ")
    vote_txt = "  ".join(f"{tf}:{_arrow(v).split()[1]}" for tf, v in votes.items())
    out.append(f"{B}│{X}  votes  {vote_txt}")
    out.append(f"{B}└──────────────────────────────────────────────────────┘{X}")

    # Forecast panel (ATR-based entry / TP / SL)
    atr = _atr(symbol)
    entry, tp, sl = _forecast(symbol, direction, atr)
    if entry > 0 and atr > 0:
        out.append("")
        out.append(f"{B}┌─ FORECAST (ATR {atr:.3f} · R:R 1:2) ────────────────────┐{X}")
        out.append(
            f"{B}│{X}  {C}Entry {entry:.3f}{X}   "
            f"{G}TP {tp:.3f}{X}   {R}SL {sl:.3f}{X}"
        )
        out.append(f"{B}└──────────────────────────────────────────────────────┘{X}")

    # Account
    if acc:
        out.append("")
        out.append(f"{B}Account{X} {acc.login} | {acc.company} | {acc.server} | {acc.currency}")
        out.append(
            f"  Balance {acc.balance:,.2f} | Equity {acc.equity:,.2f} | "
            f"Margin {acc.margin:,.2f} | Free {acc.margin_free:,.2f} | Profit {acc.profit:,.2f}"
        )
    if tick:
        spread = tick.ask - tick.bid
        out.append(f"  {B}{symbol}{X}  bid={tick.bid:.3f}  ask={tick.ask:.3f}  spread={spread:.3f}")

    # Positions
    out.append("")
    out.append(f"{B}Open positions ({len(positions)}):{X}")
    if not positions:
        out.append("  (none)")
    for p in positions:
        side = f"{G}BUY {X}" if p.type == BUY else f"{R}SELL{X}"
        pl = p.profit
        pl_col = G if pl >= 0 else R
        out.append(
            f"  #{p.ticket} {side} {p.volume:.2f} @ {p.price_open:.3f} "
            f"| cur {p.price_current:.3f} | {pl_col}P/L {pl:,.2f}{X}"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="XAUUSDc")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)

    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8")

    if not mt5.initialize():
        print(f"MT5 initialize failed: {mt5.last_error()}", file=sys.stderr)
        return 1
    try:
        if args.once:
            print(_snapshot(args.symbol, args.fast, args.slow))
            return 0
        try:
            while True:
                os.system("cls" if os.name == "nt" else "clear")
                print(_snapshot(args.symbol, args.fast, args.slow))
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())
