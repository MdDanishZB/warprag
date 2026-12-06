"""FAISS baselines: IndexFlatL2 and IndexIVFFlat, on CPU and GPU.

On the GPU, queries are passed as torch CUDA tensors through
`faiss.contrib.torch_utils`, so FAISS reads them straight from device memory and
no host<->GPU copy is timed, matching how WarpRAG is measured. If that module is
missing, NumPy arrays are used and `includes_transfer` is set to True.
"""
from __future__ import annotations

import numpy as np

from baselines.common import to_numpy, to_torch


def faiss_status() -> dict:
    try:
        import faiss
    except ImportError:
        return {"installed": False, "gpus": 0, "torch_utils": False}
    gpus = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
    try:
        import faiss.contrib.torch_utils  # noqa: F401  (patches index.search for torch tensors)
        torch_utils = True
    except Exception:
        torch_utils = False
    return {"installed": True, "version": getattr(faiss, "__version__", "?"), "gpus": gpus,
            "torch_utils": torch_utils}


_gpu_res = None


def _gpu_resources():
    global _gpu_res
    import faiss
    if _gpu_res is None:
        _gpu_res = faiss.StandardGpuResources()
    return _gpu_res


class _FaissBase:
    def __init__(self, gpu: bool):
        self.gpu = gpu
        self.device = "cuda" if gpu else "cpu"
        status = faiss_status()
        if not status["installed"]:
            raise RuntimeError("faiss is not installed")
        if gpu and status["gpus"] == 0:
            raise RuntimeError("faiss has no GPU support here (install faiss-gpu-cu12)")
        self._torch_io = gpu and status["torch_utils"]
        self.includes_transfer = gpu and not self._torch_io

    def search(self, xq, k: int):
        if self._torch_io:
            import torch
            return self.index.search(to_torch(xq, torch.float32).contiguous(), k)
        return self.index.search(np.ascontiguousarray(to_numpy(xq), dtype=np.float32), k)


class FaissFlat(_FaissBase):
    def __init__(self, gpu: bool = True):
        super().__init__(gpu)
        self.name = "faiss-flat-gpu" if gpu else "faiss-flat-cpu"

    def build(self, xb) -> None:
        import faiss
        xb = np.ascontiguousarray(xb, dtype=np.float32)
        d = xb.shape[1]
        self.index = faiss.GpuIndexFlatL2(_gpu_resources(), d) if self.gpu else faiss.IndexFlatL2(d)
        self.index.add(xb)


class FaissIVF(_FaissBase):
    """IVF-Flat with the same nlist / nprobe / training-sample size WarpRAG uses."""

    def __init__(self, nlist: int = 1024, nprobe: int = 16, gpu: bool = True,
                 train_size: int = 200_000, niter: int = 20, seed: int = 1234):
        super().__init__(gpu)
        self.nlist, self.nprobe = nlist, nprobe
        self.train_size, self.niter, self.seed = train_size, niter, seed
        self.name = "faiss-ivf-gpu" if gpu else "faiss-ivf-cpu"

    def build(self, xb) -> None:
        import faiss
        xb = np.ascontiguousarray(xb, dtype=np.float32)
        d = xb.shape[1]
        rng = np.random.default_rng(self.seed)
        sample = xb[rng.choice(xb.shape[0], min(self.train_size, xb.shape[0]), replace=False)]
        if self.gpu:
            cfg = faiss.GpuIndexIVFFlatConfig()
            self.index = faiss.GpuIndexIVFFlat(_gpu_resources(), d, self.nlist, faiss.METRIC_L2, cfg)
        else:
            self.quantizer = faiss.IndexFlatL2(d)
            self.index = faiss.IndexIVFFlat(self.quantizer, d, self.nlist, faiss.METRIC_L2)
        try:
            self.index.cp.niter = self.niter
            self.index.cp.seed = self.seed
        except AttributeError:
            pass
        self.index.train(sample)
        self.index.add(xb)
        self.set_nprobe(self.nprobe)

    def set_nprobe(self, nprobe: int) -> None:
        self.nprobe = nprobe
        try:
            self.index.nprobe = nprobe
        except AttributeError:
            self.index.setNumProbes(nprobe)

    def list_sizes(self) -> np.ndarray:
        import faiss
        idx = faiss.index_gpu_to_cpu(self.index) if self.gpu else self.index
        invlists = idx.invlists
        return np.array([invlists.list_size(i) for i in range(self.nlist)], dtype=np.int64)
