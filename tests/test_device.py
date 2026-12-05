"""Tests for GPU/CUDA optimization helpers.

Import-safe: device utilities degrade to CPU without torch, and the batch
inference test is skipped when torch is unavailable.
"""

from __future__ import annotations

import pytest

from src.utils.device import (
    autocast,
    cuda_available,
    empty_cache,
    gpu_memory_info,
    resolve_device,
)


def test_resolve_device_auto_is_valid_string():
    device = resolve_device("auto")
    assert device in {"cpu", "cuda"}
    if not cuda_available():
        assert device == "cpu"


def test_resolve_device_cuda_falls_back_to_cpu_without_gpu():
    if not cuda_available():
        assert resolve_device("cuda") == "cpu"


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == "cpu"


def test_gpu_memory_info_shape():
    info = gpu_memory_info()
    assert set(info.keys()) == {"available", "allocated_mb", "reserved_mb", "total_mb"}
    assert isinstance(info["available"], bool)
    if not cuda_available():
        assert info["available"] is False
        assert info["total_mb"] == 0.0


def test_gpu_health_shape():
    from src.utils.device import gpu_health

    health = gpu_health()
    assert set(health.keys()) == {
        "cuda_available",
        "device_count",
        "devices",
        "resolved_device",
        "memory",
    }
    assert isinstance(health["cuda_available"], bool)
    if not cuda_available():
        assert health["device_count"] == 0
        assert health["devices"] == []


def test_autocast_is_context_manager_without_gpu():
    with autocast():
        pass  # must not raise on CPU-only hosts


def test_empty_cache_is_safe_without_gpu():
    empty_cache()  # no-op on CPU


def test_batch_inference_requires_torch():
    torch = pytest.importorskip("torch")
    from src.utils.device import batch_inference

    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x * 2

    model = _Identity()
    inputs = torch.arange(10, dtype=torch.float32).reshape(10, 1)
    outputs = list(batch_inference(model, inputs, batch_size=4, device="cpu", use_amp=False))
    assert len(outputs) == 3  # 4 + 4 + 2
    assert torch.allclose(outputs[0], torch.tensor([[0.0], [2.0], [4.0], [6.0]]))


def test_batch_inference_rejects_bad_batch_size():
    torch = pytest.importorskip("torch")
    from src.utils.device import batch_inference

    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x

    with pytest.raises(ValueError):
        list(batch_inference(_Identity(), torch.zeros(2, 1), batch_size=0))
