"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/research/monte_carlo.py

Monte Carlo robustness analysis via stationary block bootstrap.

Resamples a series of periodic returns into many alternative paths to estimate
the distribution of max drawdown, terminal return and risk of ruin. Block
sampling preserves short-range autocorrelation.

Concept re-implemented from public MIT reference (Quant_Trading). No code copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import numpy as np

__all__ = ["block_bootstrap_paths", "max_drawdown", "monte_carlo_risk"]


def max_drawdown(equity: np.ndarray) -> float:
    """Return the maximum peak-to-trough drawdown as a positive fraction."""
    equity = np.asarray(equity, dtype=float)
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak == 0, 1.0, peak)
    return float(dd.max())


def block_bootstrap_paths(
    returns: np.ndarray,
    n_paths: int = 1000,
    block_size: int = 5,
    n_steps: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate bootstrap return paths by sampling contiguous blocks.

    Args:
        returns: 1-D array of periodic returns.
        n_paths: Number of alternative paths.
        block_size: Block length (preserves autocorrelation).
        n_steps: Path length (defaults to ``len(returns)``).
        seed: RNG seed.

    Returns:
        Array of shape ``(n_paths, n_steps)``.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        raise ValueError("returns must be non-empty")
    n_steps = n_steps or arr.size
    block_size = max(1, block_size)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_steps / block_size))
    starts = rng.integers(0, arr.size - block_size + 1, size=(n_paths, n_blocks))
    idx = (starts[..., None] + np.arange(block_size)).reshape(n_paths, -1)[:, :n_steps]
    return arr[idx]


def monte_carlo_risk(
    returns: np.ndarray,
    n_paths: int = 1000,
    block_size: int = 5,
    risk_of_ruin_threshold: float = 0.5,
    seed: int = 42,
) -> dict[str, float]:
    """
    Summarize Monte Carlo drawdown / return / risk-of-ruin distribution.

    Args:
        returns: Periodic returns.
        n_paths: Number of bootstrap paths.
        block_size: Block length for the bootstrap.
        risk_of_ruin_threshold: Drawdown fraction counted as "ruin".
        seed: RNG seed.

    Returns:
        Dict with mean/median/p95 max drawdown, terminal return stats and
        probability of ruin.
    """
    paths = block_bootstrap_paths(returns, n_paths, block_size, seed=seed)
    equity = np.cumprod(1.0 + paths, axis=1)
    drawdowns = np.array([max_drawdown(row) for row in equity])
    terminal = equity[:, -1] - 1.0
    return {
        "n_paths": float(n_paths),
        "dd_mean": float(drawdowns.mean()),
        "dd_median": float(np.median(drawdowns)),
        "dd_p95": float(np.quantile(drawdowns, 0.95)),
        "return_mean": float(terminal.mean()),
        "return_median": float(np.median(terminal)),
        "return_p05": float(np.quantile(terminal, 0.05)),
        "risk_of_ruin": float((drawdowns >= risk_of_ruin_threshold).mean()),
    }
