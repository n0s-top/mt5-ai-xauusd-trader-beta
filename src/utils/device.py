"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/utils/device.py

GPU / CUDA optimization helpers for the RTX 3070 (8 GB) target.

These utilities centralize device resolution, mixed-precision (AMP) autocast,
memory management and batched inference so individual models do not each
re-implement fragile CUDA handling. Everything degrades gracefully to CPU when
PyTorch or CUDA is unavailable, keeping the module import-safe in minimal CI.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - torch is a production dependency
    torch = None  # type: ignore[assignment]

__all__ = [
    "autocast",
    "batch_inference",
    "cuda_available",
    "empty_cache",
    "gpu_health",
    "gpu_memory_info",
    "resolve_device",
]


def cuda_available() -> bool:
    """Return ``True`` when a CUDA device is usable."""
    return bool(torch is not None and torch.cuda.is_available())


def resolve_device(preference: str = "auto") -> str:
    """
    Resolve a concrete torch device string.

    Args:
        preference: ``"auto"`` (CUDA when available, else CPU), ``"cuda"``,
            ``"cpu"`` or an explicit torch device string.

    Returns:
        A device string such as ``"cuda"`` or ``"cpu"``. Falls back to ``"cpu"``
        whenever the requested accelerator is unavailable.
    """
    if preference == "auto":
        return "cuda" if cuda_available() else "cpu"
    if preference.startswith("cuda") and not cuda_available():
        return "cpu"
    return preference


def gpu_memory_info() -> dict[str, float | int | bool]:
    """
    Report CUDA memory statistics in megabytes.

    Returns:
        A dictionary with ``available``, ``allocated_mb``, ``reserved_mb`` and
        ``total_mb``. All values are zeroed/``False`` when CUDA is unavailable.
    """
    if not cuda_available():
        return {
            "available": False,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "total_mb": 0.0,
        }

    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device) / (1024**2)
    reserved = torch.cuda.memory_reserved(device) / (1024**2)
    total = torch.cuda.get_device_properties(device).total_memory / (1024**2)
    return {
        "available": True,
        "allocated_mb": float(allocated),
        "reserved_mb": float(reserved),
        "total_mb": float(total),
    }


@contextlib.contextmanager
def autocast(enabled: bool = True, dtype: Any = None) -> Iterator[None]:
    """
    Enable CUDA mixed-precision autocast when supported.

    Uses ``torch.autocast`` on CUDA devices and a no-op context otherwise, so
    callers can wrap inference unconditionally without branching.
    """
    if (
        enabled
        and torch is not None
        and cuda_available()
        and hasattr(torch, "autocast")
    ):
        amp_dtype = dtype if dtype is not None else torch.float16
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            yield
    else:
        yield


def empty_cache() -> None:
    """Release cached CUDA memory when running on GPU."""
    if cuda_available():
        torch.cuda.empty_cache()


def gpu_health() -> dict[str, object]:
    """
    Report CUDA/GPU readiness for the RTX 3070 target.

    Returns:
        Dict with ``cuda_available``, ``device_count``, ``devices`` (names),
        ``resolved_device`` and ``memory`` (from :func:`gpu_memory_info`).
        Works without torch (reports CPU-only).
    """
    info = gpu_memory_info()
    devices: list[str] = []
    if cuda_available():
        count = torch.cuda.device_count()
        devices = [torch.cuda.get_device_name(i) for i in range(count)]
    else:
        count = 0
    return {
        "cuda_available": cuda_available(),
        "device_count": int(count),
        "devices": devices,
        "resolved_device": resolve_device("auto"),
        "memory": info,
    }


def batch_inference(
    model: Any,
    inputs: Any,
    batch_size: int = 64,
    device: str = "auto",
    use_amp: bool = True,
) -> Iterator[Any]:
    """
    Run ``model`` over ``inputs`` in memory-bounded batches.

    Args:
        model: A callable accepting a batched tensor and returning a tensor.
        inputs: A torch tensor whose first dimension is the sample axis.
        batch_size: Number of samples per forward pass.
        device: Target device (``"auto"`` resolves via :func:`resolve_device`).
        use_amp: Wrap each batch in :func:`autocast`.

    Yields:
        The per-batch model outputs, moved to CPU and detached.

    Raises:
        RuntimeError: If PyTorch is unavailable.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for batch_inference")

    resolved = resolve_device(device)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    model.eval()
    total = inputs.shape[0]
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = inputs[start : start + batch_size].to(resolved)
            with autocast(enabled=use_amp):
                output = model(batch)
            yield output.detach().cpu()
