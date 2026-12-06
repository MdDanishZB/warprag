"""Recall and exact nearest neighbours (CPU reference)."""
from __future__ import annotations

import numpy as np


def recall_at_k(found, gt, k: int = 10) -> float:
    """Recall@k: share of each query's true k nearest neighbours that appear in its
    returned top-k, averaged over queries (the "k@k" recall of ann-benchmarks)."""
    found = np.asarray(found)[:, :k]
    gt = np.asarray(gt)[:, :k]
    if found.shape[0] != gt.shape[0]:
        raise ValueError(f"{found.shape[0]} result rows vs {gt.shape[0]} ground-truth rows")
    hits = (found[:, :, None] == gt[:, None, :]).any(axis=2).sum()
    return float(hits) / (gt.shape[0] * k)


def exact_knn(xb: np.ndarray, xq: np.ndarray, k: int, batch: int = 256):
    """Exact k-NN by squared L2 on the CPU. Returns (D, I), sorted ascending.

    Distances use ||q||^2 - 2 q.x + ||x||^2. Small databases are done in float64 so
    the reference is accurate; large ones (> 20M values) in float32 to save memory.
    """
    xb = np.asarray(xb, dtype=np.float32)
    xq = np.asarray(xq, dtype=np.float32)
    k = min(k, xb.shape[0])
    work = np.float64 if xb.size <= 20_000_000 else np.float32
    xbw = xb.astype(work, copy=False)
    xb_norm = (xbw.astype(np.float64) ** 2).sum(axis=1)
    D = np.empty((xq.shape[0], k), dtype=np.float32)
    I = np.empty((xq.shape[0], k), dtype=np.int32)
    for s in range(0, xq.shape[0], batch):
        q = xq[s:s + batch].astype(work)
        d = (q.astype(np.float64) ** 2).sum(axis=1)[:, None] - 2.0 * (q @ xbw.T) + xb_norm[None, :]
        part = np.argpartition(d, k - 1, axis=1)[:, :k] if k < d.shape[1] else \
            np.tile(np.arange(d.shape[1]), (d.shape[0], 1))
        pd = np.take_along_axis(d, part, axis=1)
        order = np.argsort(pd, axis=1, kind="stable")
        I[s:s + batch] = np.take_along_axis(part, order, axis=1)
        D[s:s + batch] = np.take_along_axis(pd, order, axis=1)
    return D, I
