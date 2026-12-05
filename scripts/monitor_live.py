"""Hedge-fund-grade live terminal monitor for the MT5 bot (read-only).

Panels: connection, account, BUY/SELL signal (M15/M5/M1 consensus), ATR
forecast (entry/TP/SL), risk (drawdown, open risk, margin usage), and a
positions blotter. Never places orders.

Usage:
    python scripts/monitor_live.py --symbol XAUUSDc
    python scripts/monitor_live.py --symbol XAUUSDc --once
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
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

G, R, Y, C, B, X = "\033[92m", "\033[91m", "\033[93m", "\033[96m", "\033[1m", "\033[0m"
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
    return [float(r[4]) for r in rates[:-1]]  # drop forming bar


def _atr(symbol: str, n: int = 14) -> float:
    rates = mt5.copy_rates_from_pos(symbol, TF["M1"], 0, n + 1)
    if rates is None or len(rates) < 2:
        return 0.0
    trs, prev = [], None
    for row in rates:
        h, lo, c = float(row[1]), float(row[2]), float(row[4])
        tr = (h - lo) if prev is None else max(h - lo, abs(h - prev), abs(lo - prev))
        trs.append(tr)
        prev = c
    return sum(trs[-n:]) / len(trs[-n:]) if trs else 0.0


def _signal(symbol: str, fast: int, slow: int) -> tuple[int, float, dict]:
    votes = {}
    for tf in ("M15", "M5", "M1"):
        c = _closes(symbol, tf)
        votes[tf] = BUY if len(c) > slow and _ema(c, fast) > _ema(c, slow) else SELL
    active = [v for v in votes.values() if v != HOLD]
    if not active:
        return HOLD, 0.0, votes
    majority = BUY if sum(active) >= 0 else SELL
    return majority, sum(1 for v in active if v == majority) / len(active), votes


def _arrow(d: int) -> str:
    return "▲ BUY" if d > 0 else "▼ SELL"


def _col(d: int) -> str:
    return G if d > 0 else R


_ANSI = re.compile(r"\033\[[0-9;]*m")
W = 60  # total visible panel width (including borders)


def _vlen(s: str) -> int:
    return len(_ANSI.sub("", s))


def _pad(s: str, w: int) -> str:
    return s + " " * max(0, w - _vlen(s))


def _panel(title: str, lines: list[str]) -> list[str]:
    head = f"┌─ {title} "
    top = head + "─" * max(0, W - 2 - _vlen(head)) + "┐"
    body = [f"│ {_pad(ln, W - 4)} │" for ln in lines]
    bot = "└" + "─" * (W - 2) + "┘"
    return [top, *body, bot]


class Monitor:
    def __init__(self, symbol: str, fast: int, slow: int) -> None:
        self.symbol = symbol
        self.fast = fast
        self.slow = slow
        self.peak_equity = 0.0

    def snapshot(self) -> str:
        acc = mt5.account_info()
        tick = mt5.symbol_info_tick(self.symbol)
        positions = mt5.positions_get(symbol=self.symbol) or []
        info = mt5.symbol_info(self.symbol)
        contract = float(getattr(info, "trade_contract_size", 100.0) or 100.0) if info else 100.0
        direction, conf, votes = _signal(self.symbol, self.fast, self.slow)
        atr = _atr(self.symbol)
        entry, tp, sl = self._forecast(direction, atr, tick)

        out = [f"{C}{B}=== MT5 HEDGE-FUND MONITOR  |  {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC ==={X}"]

        # Connection / account
        acc_lines = []
        if acc:
            self.peak_equity = max(self.peak_equity, acc.equity)
            dd = (self.peak_equity - acc.equity) / self.peak_equity if self.peak_equity > 0 else 0.0
            margin_pct = (acc.margin / acc.margin_free * 100) if acc.margin_free > 0 else 0.0
            acc_lines = [
                f"{acc.login} | {acc.company} | {acc.server} | {acc.currency}",
                f"Balance {acc.balance:,.2f} | Equity {acc.equity:,.2f} | Profit {acc.profit:,.2f}",
                f"Margin {acc.margin:,.2f} | Free {acc.margin_free:,.2f} | Level {acc.margin_level:.1f}%",
                f"{Y}Drawdown {dd*100:.2f}%{X} (peak {self.peak_equity:,.2f}) | Margin used {margin_pct:.1f}%",
            ]
            if tick:
                acc_lines.append(
                    f"{B}{self.symbol}{X}  bid={tick.bid:.3f}  ask={tick.ask:.3f}  spread={tick.ask-tick.bid:.3f}"
                )
        else:
            acc_lines = ["unavailable (not connected)"]
        out += _panel("ACCOUNT", acc_lines)

        # Signal
        vote_txt = "  ".join(f"{tf}:{_arrow(v).split()[1]}" for tf, v in votes.items())
        out += _panel("SIGNAL", [
            f"{_col(direction)}{B}{_arrow(direction)}{X}  confidence {B}{conf*100:.1f}%{X}",
            f"votes  {vote_txt}",
        ])

        # Forecast
        if entry > 0 and atr > 0:
            out += _panel(f"FORECAST  ATR {atr:.3f}  R:R 1:2", [
                f"{C}Entry {entry:.3f}{X}   {G}TP {tp:.3f}{X}   {R}SL {sl:.3f}{X}",
            ])

        # Risk / positions
        open_risk = 0.0
        pos_lines = []
        for p in positions:
            side = f"{G}BUY {X}" if p.type == BUY else f"{R}SELL{X}"
            pl = p.profit
            pl_col = G if pl >= 0 else R
            if getattr(p, "sl", 0):
                open_risk += abs(p.price_open - p.sl) * p.volume * contract
            pos_lines.append(
                f"#{p.ticket} {side} {p.volume:.2f} @ {p.price_open:.3f} "
                f"| cur {p.price_current:.3f} | {pl_col}{pl:,.2f}{X}"
            )
        if not pos_lines:
            pos_lines = ["(none)"]
        out += _panel(f"POSITIONS ({len(positions)})  open risk {open_risk:,.2f}", pos_lines)
        return "\n".join(out)

    @staticmethod
    def _forecast(direction: int, atr: float, tick) -> tuple[float, float, float]:
        entry = (tick.ask if direction > 0 else tick.bid) if tick else 0.0
        if direction > 0:
            return entry, entry + 4 * atr, entry - 2 * atr
        return entry, entry - 4 * atr, entry + 2 * atr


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
    mon = Monitor(args.symbol, args.fast, args.slow)
    try:
        if args.once:
            print(mon.snapshot())
            return 0
        try:
            while True:
                os.system("cls" if os.name == "nt" else "clear")
                print(mon.snapshot())
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())
