"""WarpRAG exact search, two-step version (Phase 1).

    step 1  distance kernel   writes D = ||x||^2 - 2 q.x  for a chunk of the database
    step 2  warp-select top-K reads D back and keeps the K best per query

The full (queries x 1M) distance matrix would not fit for big batches
(4,096 x 1M x 4 B = 16 GB), so the database is processed in chunks sized to
`mem_budget_gb`, and each chunk's top-K becomes a partial list that
merge_partials reduces at the end. Writing and re-reading D is the memory
traffic that Phase 2's fused kernel removes.

`distance="tiled"` uses our shared-memory kernel; `distance="cublas"` swaps
step 1 for cuBLAS SGEMM, as a strong reference for the large-batch regime.
"""
from __future__ import annotations

import math

import cupy as cp

from engine import ops


class CudaBruteForce:
    device = "cuda"
    includes_transfer = False

    def __init__(self, distance: str = "tiled", mem_budget_gb: float = 1.0):
        if distance not in ("tiled", "cublas"):
            raise ValueError("distance must be 'tiled' or 'cublas'")
        self.distance = distance
        self.mem_budget = int(mem_budget_gb * 2**30)
        self.name = "warprag-twostep" if distance == "tiled" else "warprag-twostep-cublas"
        self._dist_fn = ops.l2_distance_tiled if distance == "tiled" else ops.l2_distance_cublas

    def build(self, xb) -> None:
        self.xb = ops.as_f32(xb)
        self.xnorm = ops.row_norms(self.xb)

    def search(self, xq, k: int):
        Q = ops.as_f32(xq)
        K = ops.pick_K(k)
        nq, N = Q.shape[0], self.xb.shape[0]

        chunk = max(1, min(N, self.mem_budget // (4 * nq)))  # database vectors per chunk
        nchunks = math.ceil(N / chunk)
        nsplit = ops.choose_nsplit(nq, chunk)
        total = nchunks * nsplit
        pd = cp.empty((nq, total, K), dtype=cp.float32)
        pi = cp.empty((nq, total, K), dtype=cp.int32)
        buf = cp.empty(nq * chunk, dtype=cp.float32)

        for c in range(nchunks):
            s, e = c * chunk, min(N, (c + 1) * chunk)
            D = buf[: nq * (e - s)].reshape(nq, e - s)
            self._dist_fn(Q, self.xb[s:e], self.xnorm[s:e], D)
            ops.topk_rows(D, K, pd, pi, nsplit=nsplit, id_offset=s,
                          part_base=c * nsplit, total_parts=total)

        if total == 1:
            Dk, Ik = pd[:, 0, :], pi[:, 0, :]
        else:
            Dk, Ik = ops.merge_uniform(pd, pi, K)
        Dk = Dk + ops.row_norms(Q)[:, None]  # add the ||q||^2 term back: true squared L2
        return Dk[:, :k], Ik[:, :k]
