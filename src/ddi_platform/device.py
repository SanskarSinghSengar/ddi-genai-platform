"""Centralized CPU/CUDA/automatic PyTorch device selection."""

from __future__ import annotations

from typing import Any, Literal

DeviceRequest = Literal["auto", "cpu", "cuda"]


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for device selection. Activate the configured ML environment."
        ) from exc
    return torch


def resolve_device(request: str = "auto") -> Any:
    """Resolve ``auto``, ``cpu`` or ``cuda`` to a ``torch.device``."""
    normalized = request.lower().strip()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")

    torch = _torch()
    cuda_available = bool(torch.cuda.is_available())
    if normalized == "cuda" and not cuda_available:
        raise RuntimeError(
            "CUDA was explicitly requested, but PyTorch reports CUDA unavailable. "
            "Check the PyTorch CUDA build, NVIDIA driver, and GPU visibility."
        )
    return torch.device("cuda" if normalized == "cuda" or (normalized == "auto" and cuda_available) else "cpu")


def get_device_info() -> dict[str, Any]:
    """Return runtime versions and visible accelerator details."""
    torch = _torch()
    available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if available else None
    memory_bytes = (
        int(torch.cuda.get_device_properties(0).total_memory) if available else None
    )
    return {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": available,
        "device_count": int(torch.cuda.device_count()),
        "gpu_name": gpu_name,
        "gpu_memory_bytes": memory_bytes,
    }
