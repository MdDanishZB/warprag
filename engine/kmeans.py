"""GPU k-means (Lloyd's algorithm) for the IVF coarse quantizer (Phase 3).

Each iteration:
  assignment  nearest centroid of every training vector: the Phase 2 fused
              kernel with K = 1 and the centroids as the "database"
  update      kmeans_accumulate (atomicAdd sums + counts), kmeans_divide
  re-seed     an empty cluster takes over half of the largest cluster: it gets
              that centroid nudged by a small random vector, the big centroid
              is nudged the other way, so the next assignment splits the
              cluster in two (the strategy FAISS uses)

Initialisation: `nlist` distinct training vectors chosen with a fixed seed.
The objective (sum of squared distances to the assigned centroid) is recorded
each iteration and should never increase, apart from float noise.
"""
from __future__ import annotations

import time

import cupy as cp
import numpy as np

from engine import ops
from engine.fused import fused_search


def assign_nearest(X: cp.ndarray, C: cp.ndarray, cnorm: cp.ndarray | None = None):
    """(assignment int32 (n,), squared distance float32 (n,)) of every row of X to its nearest centroid."""
    cnorm = ops.row_norms(C) if cnorm is None else cnorm
    D, I = fused_search(X, C, cnorm, 1)
    return cp.ascontiguousarray(I[:, 0]), D[:, 0]


def _reseed_empty(C: cp.ndarray, counts: cp.ndarray, rng: np.random.Generator, eps: float = 1e-3) -> int:
    cnt = cp.asnumpy(counts).astype(np.int64)
    empty = np.flatnonzero(cnt == 0)
    if empty.size == 0:
        return 0
    Ch = cp.asnumpy(C)
    for c in empty:
        j = int(np.argmax(cnt))
        noise = rng.standard_normal(Ch.shape[1]).astype(np.float32) * eps * (np.abs(Ch[j]).mean() + 1e-6)
        Ch[c] = Ch[j] + noise
        Ch[j] = Ch[j] - noise
        cnt[c] = cnt[j] // 2
        cnt[j] -= cnt[c]
    C[...] = cp.asarray(Ch)
    return int(empty.size)


def train_kmeans(x, nlist: int, niter: int = 20, seed: int = 1234, verbose: bool = False):
    """Returns (centroids (nlist, d) float32 on the GPU, stats dict)."""
    X = ops.as_f32(x)
    n = X.shape[0]
    if n < nlist:
        raise ValueError(f"need at least nlist={nlist} training vectors, got {n}")
    rng = np.random.default_rng(seed)
    C = X[cp.asarray(rng.choice(n, nlist, replace=False))].copy()
    xnorm = ops.row_norms(X)
    objective, reseeded = [], []
    t0 = time.perf_counter()
    for it in range(niter):
        assign, d = assign_nearest(X, C)
        objective.append(float((d + xnorm).sum()))
        counts = ops.kmeans_update(X, assign, C)
        reseeded.append(_reseed_empty(C, counts, rng))
        if verbose:
            print(f"  k-means iter {it:2d}: objective {objective[-1]:.4e}, re-seeded {reseeded[-1]}")
    cp.cuda.Device().synchronize()
    return C, {"train_s": time.perf_counter() - t0, "objective": objective, "reseeded": reseeded,
               "n_train": n, "niter": niter}
