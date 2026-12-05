"""Real-time trading loop (dry-run by default; real orders need --execute --confirm-live).

Modes:
  - single timeframe trend (default)
  - --hybrid : fuse M15 trend + M5 structure + M1 entry via HybridSignalEngine

Fixes: MT5Connector(config=...), RiskEngine sizing, broker position sync,
SELL support, position updated only on a successful order.

Usage:
    python scripts/run_live.py --symbol XAUUSDc --timeframe M1
    python scripts/run_live.py --symbol XAUUSDc --hybrid
    python scripts/run_live.py --symbol XAUUSDc --execute --confirm-live
"""

from __future__ import annotations

import argparse
import contextlib
import sys

import numpy as np
import pandas as pd

from src.core.config import TradingConfig
from src.data.live_stream import MT5LiveStream
from src.strategies.hybrid import BUY, SELL, HybridSignalEngine
from src.strategies.trend_regime import trend_regime_target

FLAT = 0


def _net_lots(connector, symbol: str) -> int:
    try:
        positions = connector.get_positions(symbol) or []
        return int(
            sum(
                float(p.get("volume", 0.0)) * (1 if int(p.get("type", 0)) == 0 else -1)
                for p in positions
            )
        )
    except Exception:
        return 0


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 14) -> float:
    if len(close) < 2:
        return 0.0
    prev = np.roll(close, 1)
    prev[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    return float(np.mean(tr[-n:]))


def _frame(buf: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [b["time"] for b in buf],
            "open": [b["open"] for b in buf],
            "high": [b["high"] for b in buf],
            "low": [b["low"] for b in buf],
            "close": [b["close"] for b in buf],
        }
    )


def _single_desired(args, c, h, lo) -> int:
    target = trend_regime_target(
        c, h, lo, fast=args.fast, slow=args.slow,
        trend_win=max(args.slow * 4, 200), periods=252,
    )[-1]
    ema_slow = float(pd.Series(c).ewm(span=args.slow, adjust=False).mean().iloc[-1])
    if target > 0.5:
        return BUY
    return SELL if c[-1] < ema_slow else FLAT


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="XAUUSDc")
    p.add_argument("--timeframe", default="M1", choices=["M1", "M5", "M15"])
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--poll", type=float, default=1.0)
    p.add_argument("--hybrid", action="store_true", help="Fuse M15/M5/M1")
    p.add_argument("--min-confidence", type=float, default=0.6)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--confirm-live", action="store_true")
    args = p.parse_args(argv)

    if args.execute and not args.confirm_live:
        raise SystemExit("Refusing to trade: pass --confirm-live with --execute")

    cfg = TradingConfig()
    connector = None
    risk = None
    if args.execute:
        from src.trading.mt5_connector import MT5Connector
        from src.trading.risk_engine import RiskEngine

        connector = MT5Connector(config=cfg)
        balance = 0.0
        with contextlib.suppress(Exception):
            balance = float(getattr(connector.get_account_info(), "balance", 0.0) or 0.0)
        risk = RiskEngine(cfg, balance if balance > 0 else 10000.0)

    streams = {
        tf: MT5LiveStream(args.symbol, tf, poll=args.poll)
        for tf in (("M15", "M5", "M1") if args.hybrid else (args.timeframe,))
    }
    engine = HybridSignalEngine(args.fast, args.slow, args.min_confidence) if args.hybrid else None
    buffers: dict[str, list[dict]] = {tf: [] for tf in streams}
    position = _net_lots(connector, args.symbol) if connector else 0
    clock = "M1" if args.hybrid else args.timeframe

    print(f"Live loop started | symbol={args.symbol} hybrid={args.hybrid} "
          f"execute={args.execute} position={position}")
    try:
        for bars in streams[clock]:
            for b in bars:
                buffers[clock].append({k: float(b[k]) for k in ("time", "open", "high", "low", "close")})
            if args.hybrid:
                for tf in ("M5", "M15"):
                    for b in streams[tf].closed_bars():
                        buffers[tf].append({k: float(b[k]) for k in ("time", "open", "high", "low", "close")})
            if len(buffers[clock]) < args.warmup:
                continue

            if args.hybrid:
                decision = engine.decide(
                    _frame(buffers["M15"][-args.warmup :]),
                    _frame(buffers["M5"][-args.warmup :]),
                    _frame(buffers["M1"][-args.warmup :]),
                )
                desired = decision.direction if engine.should_trade(decision) else FLAT
                print(f"HYBRID {decision.direction} conf={decision.confidence:.2f} votes={decision.votes}")
            else:
                buf = buffers[clock]
                c = np.array([b["close"] for b in buf[-args.warmup :]])
                h = np.array([b["high"] for b in buf[-args.warmup :]])
                lo = np.array([b["low"] for b in buf[-args.warmup :]])
                desired = _single_desired(args, c, h, lo)

            if desired == position:
                continue
            print(f"SIGNAL {desired} (was {position})")
            if connector is None:
                position = desired
                continue

            c = np.array([b["close"] for b in buffers[clock][-args.warmup :]])
            h = np.array([b["high"] for b in buffers[clock][-args.warmup :]])
            lo = np.array([b["low"] for b in buffers[clock][-args.warmup :]])
            market = pd.DataFrame({"atr": [_atr(h, lo, c)] * len(c), "close": c})
            lots = abs(position) if desired == FLAT else risk.calculate_position_size(args.symbol, market)
            if lots <= 0:
                print("size 0 -> skip")
                continue

            from src.core.constants import SignalDirection
            from src.core.schemas import TradeSignal

            direction = desired if desired != FLAT else (BUY if position < 0 else SELL)
            price, atr = float(c[-1]), max(_atr(h, lo, c), 1e-6)
            sig = TradeSignal(
                symbol=args.symbol,
                direction=SignalDirection.BUY if direction > 0 else SignalDirection.SELL,
                entry_price=price,
                stop_loss=price - direction * 2 * atr,
                take_profit=price + direction * 4 * atr,
                lot_size=float(lots),
                algorithm="live_hybrid" if args.hybrid else "live_trend",
                confidence=0.6,
            )
            decision_risk = risk.validate_signal(sig, market, [])
            if not decision_risk.is_approved:
                print(f"risk rejected: {decision_risk.reason}")
                continue
            try:
                ticket = connector.place_order(sig)
                print(f"ORDER sent ticket={ticket}")
                position = desired
            except Exception as exc:
                print(f"ORDER failed: {exc}")
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        for s in streams.values():
            s.stop()
        if connector is not None:
            connector.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
