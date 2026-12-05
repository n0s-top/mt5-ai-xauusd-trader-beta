"""Print CUDA/GPU readiness for the RTX 3070 target.

Usage:
    python scripts/gpu_check.py

Exit code 0 if CUDA is available, 1 otherwise (CPU-only fallback).
"""

from __future__ import annotations

import sys

from src.utils.device import gpu_health


def main() -> int:
    health = gpu_health()
    print("GPU Health Check")
    print(f"  CUDA available : {health['cuda_available']}")
    print(f"  Device count   : {health['device_count']}")
    print(f"  Resolved device: {health['resolved_device']}")
    for i, name in enumerate(health["devices"]):
        print(f"  GPU {i}: {name}")
    mem = health["memory"]
    print(
        f"  Memory (MB)    : total={mem['total_mb']:.0f} "
        f"allocated={mem['allocated_mb']:.0f} reserved={mem['reserved_mb']:.0f}"
    )
    if not health["cuda_available"]:
        print("  -> CPU-only. Install a CUDA build of PyTorch to use the RTX 3070.")
    return 0 if health["cuda_available"] else 1


if __name__ == "__main__":
    sys.exit(main())
