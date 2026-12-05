"""Real-time trading loop (dry-run by default; real orders need --execute --confirm-live).

Fixes: proper MT5Connector(config=...), RiskEngine sizing, broker position sync,
SELL support, and position only updated on a successful order.

Usage:
    python scripts/run_live.py --symbol XAUUSDc --timeframe M1          # dry-run
    python scripts/run_live.py --symbol XAUUSDc --execute --confirm-live # REAL
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from src.core.config import TradingConfig
from src.data.live_stream import MT5LiveStream
from src.strategies.trend_regime import trend_regime_target

BUY, SELL, FLAT = 1, -1, 0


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

    cfg = TradingConfig()
    connector = None
    risk = None
    if args.execute:
        from src.trading.mt5_connector import MT5Connector
        from src.trading.risk_engine import RiskEngine

        connector = MT5Connector(config=cfg)
        balance = 0.0
        try:
            info = connector.get_account_info()
            balance = float(getattr(info, "balance", 0.0) or 0.0)
        except Exception:
            pass
        risk = RiskEngine(cfg, balance if balance > 0 else 10000.0)

    stream = MT5LiveStream(args.symbol, args.timeframe, poll=args.poll)
    closes: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    position = _net_lots(connector, args.symbol) if connector else 0

    print(f"Live loop started | symbol={args.symbol} tf={args.timeframe} "
          f"execute={args.execute} position={position}")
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
            target = trend_regime_target(
                c, h, lo, fast=args.fast, slow=args.slow,
                trend_win=max(args.slow * 4, 200), periods=252,
            )[-1]
            ema_slow = float(pd.Series(c).ewm(span=args.slow, adjust=False).mean().iloc[-1])
            if target > 0.5:
                desired = BUY
            elif c[-1] < ema_slow:
                desired = SELL
            else:
                desired = FLAT

            if desired == position:
                continue

            print(f"SIGNAL {desired} (was {position}) @ {bars[-1]['time']}")
            if connector is None:
                position = desired
                continue

            market = pd.DataFrame({"atr": [_atr(h, lo, c)] * len(c), "close": c})
            lots = abs(position) if desired == FLAT else risk.calculate_position_size(
                args.symbol, market
            )
            if lots <= 0:
                print("size 0 -> skip")
                continue

            from src.core.constants import SignalDirection
            from src.core.schemas import TradeSignal

            direction = desired if desired != FLAT else (BUY if position < 0 else SELL)
            price = float(c[-1])
            atr = max(_atr(h, lo, c), 1e-6)
            sig = TradeSignal(
                symbol=args.symbol,
                direction=SignalDirection.BUY if direction > 0 else SignalDirection.SELL,
                entry_price=price,
                stop_loss=price - direction * 2 * atr,
                take_profit=price + direction * 4 * atr,
                lot_size=float(lots),
                algorithm="live_trend",
                confidence=float(target),
            )
            decision = risk.validate_signal(sig, market, [])
            if not decision.is_approved:
                print(f"risk rejected: {decision.reason}")
                continue
            try:
                ticket = connector.place_order(sig)
                print(f"ORDER sent ticket={ticket}")
                position = desired  # only on success
            except Exception as exc:
                print(f"ORDER failed: {exc}")
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        stream.stop()
        if connector is not None:
            connector.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
