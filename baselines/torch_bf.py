"""GPU brute force in PyTorch: matmul + topk, the "obvious few lines" to beat.

It writes the full (queries x database) distance block to GPU memory and reads it
back for topk, which is exactly the traffic WarpRAG's fused kernel removes.
"""
from __future__ import annotations

import numpy as np

from baselines.common import to_torch


class TorchBruteForce:
    name = "torch-flat-gpu"
    device = "cuda"
    includes_transfer = False  # given device-resident queries

    def __init__(self, mem_budget_gb: float = 2.0):
        self.mem_budget = int(mem_budget_gb * 2**30)

    def build(self, xb) -> None:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False  # keep FP32 (T4 has no TF32 anyway)
        self.xb = to_torch(np.ascontiguousarray(xb, dtype=np.float32))
        self.xb_norm = (self.xb * self.xb).sum(dim=1)

    def search(self, xq, k: int):
        import torch
        q = to_torch(xq, torch.float32)
        n = self.xb.shape[0]
        rows = max(1, self.mem_budget // (4 * n))  # queries per distance block
        Ds, Is = [], []
        for s in range(0, q.shape[0], rows):
            qb = q[s:s + rows]
            d = torch.addmm(self.xb_norm[None, :], qb, self.xb.T, beta=1.0, alpha=-2.0)
            dv, iv = torch.topk(d, k, dim=1, largest=False, sorted=True)
            Ds.append(dv + (qb * qb).sum(dim=1, keepdim=True))
            Is.append(iv)
        return (Ds[0], Is[0]) if len(Ds) == 1 else (torch.cat(Ds), torch.cat(Is))
