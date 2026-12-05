"""Trading modules: connectors and risk management."""

from __future__ import annotations

from src.core.schemas import TradeSignal
from src.trading.backtester import BacktestEngine, PerformanceReport
from src.trading.capital_allocator import (
    AllocationRequest,
    AllocationResult,
    CapitalAllocator,
    RejectionCode,
    StrategyConfig,
)
from src.trading.fill_model import FillModel, FillResult
from src.trading.kelly import KellySizer
from src.trading.mt5_connector import MT5Connector
from src.trading.position_sync import PositionDrift, net_lots, reconcile, signed_volume
from src.trading.risk_engine import RiskDecision, RiskEngine
from src.trading.safety_supervisor import ReconciliationResult, SafetySupervisor
from src.trading.volatility_breaker import VolatilityBreaker, VolatilityState

__all__ = [
    "AllocationRequest",
    "AllocationResult",
    "BacktestEngine",
    "CapitalAllocator",
    "FillModel",
    "FillResult",
    "KellySizer",
    "MT5Connector",
    "PerformanceReport",
    "PositionDrift",
    "ReconciliationResult",
    "RejectionCode",
    "RiskDecision",
    "RiskEngine",
    "SafetySupervisor",
    "StrategyConfig",
    "TradeSignal",
    "VolatilityBreaker",
    "VolatilityState",
    "net_lots",
    "reconcile",
    "signed_volume",
]
