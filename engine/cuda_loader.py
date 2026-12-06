"""Load CUDA C++ kernels from warprag/kernels/ with CuPy RawModule.

Kernels are compiled at runtime by NVRTC, so Kaggle/Colab need no build step.

* Quoted includes (``#include "common.cuh"``) are pasted in here rather than
  resolved by NVRTC with ``-I``. CuPy caches compiled kernels by source text, so
  this way an edit to a header also triggers a recompile.
* Templated kernels (``topk_rows<10>``) are compiled per instantiation through
  ``name_expressions`` and fetched with the same expression string.

Run ``python -m engine.cuda_loader`` to print the GPU and run the smoke test.
"""
from __future__ import annotations

import re
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parents[1] / "kernels"
NVRTC_OPTIONS = ("-std=c++17",)

_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"[ \t]*$', re.MULTILINE)
_PRAGMA_ONCE_RE = re.compile(r"^[ \t]*#[ \t]*pragma[ \t]+once[ \t]*$", re.MULTILINE)
_modules: dict = {}


def read_source(fname: str, _seen: set | None = None) -> str:
    """Return the source of ``kernels/fname`` with quoted includes inlined (once each)."""
    seen = set() if _seen is None else _seen
    if fname in seen:
        return ""
    seen.add(fname)
    text = _PRAGMA_ONCE_RE.sub("", (KERNEL_DIR / fname).read_text())

    def _inline(m: re.Match) -> str:
        name = m.group(1)
        return f"// ---- begin {name} ----\n{read_source(name, seen)}\n// ---- end {name} ----"

    return _INCLUDE_RE.sub(_inline, text)


def load_module(fname: str, name_expressions: tuple[str, ...] = ()):
    """Compile (once per process) and return a ``cupy.RawModule`` for ``kernels/fname``."""
    import cupy as cp

    key = (fname, tuple(name_expressions))
    mod = _modules.get(key)
    if mod is None:
        kwargs = {"code": read_source(fname), "options": NVRTC_OPTIONS}
        if name_expressions:
            kwargs["name_expressions"] = list(name_expressions)
        mod = cp.RawModule(**kwargs)
        _modules[key] = mod
    return mod


def get_kernel(fname: str, name: str):
    """Fetch a kernel. Template instantiations ("fill_k<10>") are compiled on demand."""
    exprs = (name,) if "<" in name else ()
    return load_module(fname, exprs).get_function(name)


def kernel_resources(fn) -> dict:
    """Registers, local memory (non-zero means spills or local arrays) and static shared memory."""
    out = {}
    for attr in ("num_regs", "local_size_bytes", "shared_size_bytes", "max_threads_per_block"):
        try:
            out[attr] = int(getattr(fn, attr))
        except Exception:  # attribute names differ slightly across CuPy versions
            pass
    return out


def device_info(device: int = 0) -> dict:
    import cupy as cp

    props = cp.cuda.runtime.getDeviceProperties(device)
    name = props["name"]
    free, total = cp.cuda.Device(device).mem_info
    return {
        "name": name.decode() if isinstance(name, bytes) else str(name),
        "compute_capability": f"{props['major']}.{props['minor']}",
        "sm_count": int(props["multiProcessorCount"]),
        "total_mem_gb": round(total / 2**30, 2),
        "free_mem_gb": round(free / 2**30, 2),
        "l2_cache_mb": round(props.get("l2CacheSize", 0) / 2**20, 2),
        "shared_mem_per_block_kb": props.get("sharedMemPerBlock", 0) // 1024,
        "cupy_version": cp.__version__,
    }


def smoke_test(verbose: bool = True) -> bool:
    """Check template instantiation, header inlining and warp shuffles on the GPU."""
    import cupy as cp
    import numpy as np

    n = 1000
    for K in (1, 10, 16, 32, 64):
        fn = get_kernel("smoke.cu", f"fill_k<{K}>")
        out = cp.zeros(n, dtype=cp.int32)
        fn(((n + 255) // 256,), (256,), (out, np.int32(n)))
        expected = K * 1000 + np.arange(n, dtype=np.int32)
        if not np.array_equal(cp.asnumpy(out), expected):
            raise AssertionError(f"fill_k<{K}> produced wrong output")
        if verbose:
            print(f"  fill_k<{K}> ok  {kernel_resources(fn)}")

    rows, cols = 777, 333
    x = cp.asarray(np.random.default_rng(0).standard_normal((rows, cols)).astype(np.float32))
    out = cp.empty(rows, dtype=cp.float32)
    fn = get_kernel("smoke.cu", "warp_row_sum")
    threads = 256
    fn(((rows * 32 + threads - 1) // threads,), (threads,), (x, np.int32(rows), np.int32(cols), out))
    ref = cp.asnumpy(x).astype(np.float64).sum(axis=1)
    if not np.allclose(cp.asnumpy(out), ref, rtol=1e-4, atol=1e-3):
        raise AssertionError("warp_row_sum disagrees with NumPy")
    if verbose:
        print(f"  warp_row_sum ok  {kernel_resources(fn)}")
        print("Smoke test passed: templates, header inlining and warp shuffles work.")
    return True


if __name__ == "__main__":
    for k, v in device_info().items():
        print(f"{k:>24}: {v}")
    smoke_test()
