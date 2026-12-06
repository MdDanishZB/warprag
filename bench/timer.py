"""Timing helpers: warm-up runs, then the median and p99 of repeated runs.

GPU code is timed with CUDA events recorded on the default stream, which orders
with both CuPy and PyTorch work on the legacy default stream.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Stats:
    median_ms: float
    p50_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float
    n: int

    @classmethod
    def from_samples(cls, samples_ms) -> "Stats":
        a = np.asarray(samples_ms, dtype=np.float64)
        return cls(median_ms=float(np.median(a)), p50_ms=float(np.percentile(a, 50)),
                   p99_ms=float(np.percentile(a, 99)), mean_ms=float(a.mean()),
                   std_ms=float(a.std()), n=int(a.size))

    def as_dict(self, prefix: str = "") -> dict:
        return {prefix + k: v for k, v in asdict(self).items()}


def _gpu_backend():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return "cupy"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "torch"
    except Exception:
        pass
    return None


def synchronize() -> None:
    backend = _gpu_backend()
    if backend == "cupy":
        import cupy as cp
        cp.cuda.Device().synchronize()
    if backend in ("cupy", "torch"):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass


def time_gpu(fn, warmup: int = 2, repeat: int = 10) -> Stats:
    """Time `fn()` with CUDA events. Each sample covers one full call."""
    backend = _gpu_backend()
    if backend is None:
        raise RuntimeError("no CUDA GPU available")
    for _ in range(warmup):
        fn()
    synchronize()
    samples = []
    if backend == "cupy":
        import cupy as cp
        start, end = cp.cuda.Event(), cp.cuda.Event()
        for _ in range(repeat):
            start.record()
            fn()
            end.record()
            end.synchronize()
            synchronize()  # in case fn used another library's stream
            samples.append(cp.cuda.get_elapsed_time(start, end))
    else:
        import torch
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(repeat):
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
    return Stats.from_samples(samples)


def time_cpu(fn, warmup: int = 1, repeat: int = 5) -> Stats:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return Stats.from_samples(samples)


def time_fn(fn, device: str, warmup: int = 2, repeat: int = 10) -> Stats:
    return time_gpu(fn, warmup, repeat) if device == "cuda" else time_cpu(fn, min(warmup, 1), repeat)
