"""WarpRAG exact search, fused version (Phase 2, Contribution A).

One kernel computes distances tile by tile and pushes each one straight into
register top-K queues, so the (queries x database) distance matrix is never
written to or read from GPU memory. See kernels/fused_topk.cu.

`fused_search` is also the building block for later phases: k-means
assignment (K=1 against the centroids) and the IVF coarse search (K=nprobe).
"""
from __future__ import annotations

import cupy as cp

from engine import ops


def fused_search(Q: cp.ndarray, X: cp.ndarray, xnorm: cp.ndarray, k: int, **kw):
    """Top-k by ||x||^2 - 2 q.x (no ||q||^2 term). Returns (D, I), each (nq, k)."""
    D, I = ops.fused_topk(Q, X, xnorm, ops.pick_K(k), **kw)
    return D[:, :k], I[:, :k]


class CudaFusedBruteForce:
    name = "warprag-fused"
    device = "cuda"
    includes_transfer = False

    def __init__(self, variant: str | None = None, small_batch: int = ops.FUSED_SMALL_BATCH):
        self.variant = variant          # None = pick q1 / q8 by batch size
        self.small_batch = small_batch
        if variant:
            self.name = f"warprag-fused-{variant}"

    def build(self, xb) -> None:
        self.xb = ops.as_f32(xb)
        self.xnorm = ops.row_norms(self.xb)

    def search(self, xq, k: int):
        Q = ops.as_f32(xq)
        D, I = fused_search(Q, self.xb, self.xnorm, k, variant=self.variant,
                            small_batch=self.small_batch)
        return D + ops.row_norms(Q)[:, None], I  # true squared L2
