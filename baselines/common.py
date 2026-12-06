"""Moving arrays between NumPy, CuPy and PyTorch (zero-copy on the GPU via DLPack)."""
from __future__ import annotations

import gc
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def has_cupy() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@lru_cache(maxsize=None)
def has_torch_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def has_gpu() -> bool:
    return has_cupy() or has_torch_cuda()


def _kind(x) -> str:
    mod = type(x).__module__
    if mod.startswith("cupy"):
        return "cupy"
    if mod.startswith("torch"):
        return "torch"
    return "numpy"


def to_numpy(x) -> np.ndarray:
    kind = _kind(x)
    if kind == "cupy":
        import cupy as cp
        return cp.asnumpy(x)
    if kind == "torch":
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_torch(x, dtype=None):
    """A CUDA torch tensor sharing memory with `x` when `x` is already on the GPU."""
    import torch
    kind = _kind(x)
    if kind == "torch":
        t = x
    elif kind == "cupy":
        t = torch.from_dlpack(x)
    else:
        t = torch.from_numpy(np.ascontiguousarray(x)).cuda()
    return t.to(dtype) if dtype is not None and t.dtype != dtype else t


def to_cupy(x, dtype=None):
    import cupy as cp
    kind = _kind(x)
    if kind == "cupy":
        a = x
    elif kind == "torch":
        a = cp.from_dlpack(x.contiguous())
    else:
        a = cp.asarray(np.ascontiguousarray(x))
    return a.astype(dtype, copy=False) if dtype is not None else a


def to_device(x):
    """Put a float32 array on the GPU: CuPy if installed, otherwise PyTorch."""
    if has_cupy():
        import cupy as cp
        return to_cupy(x, cp.float32)
    if has_torch_cuda():
        import torch
        return to_torch(x, torch.float32)
    raise RuntimeError("no CUDA GPU available")


def free_gpu_memory() -> None:
    """Return cached blocks to the driver so the next method starts from a clean GPU."""
    gc.collect()
    if has_cupy():
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    if has_torch_cuda():
        import torch
        torch.cuda.empty_cache()


def gpu_memory_used_mb() -> float:
    """Device memory in use right now (driver view, all libraries), in MB."""
    if has_cupy():
        import cupy as cp
        free, total = cp.cuda.Device().mem_info
        return (total - free) / 2**20
    if has_torch_cuda():
        import torch
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**20
    return 0.0
