"""WarpRAG approximate search: IVF-Flat index built and searched on the GPU (Phase 3).

Build
  1. k-means on a training sample (engine/kmeans.py) -> nlist centroids
  2. assign every database vector to its nearest centroid (fused kernel, K=1)
  3. ivf_count -> exclusive_scan (list offsets) -> ivf_scatter: every list
     becomes one contiguous block of vectors, with the original ids alongside

Search (per batch of queries)
  1. coarse search: the nprobe nearest centroids of each query (fused kernel, K=nprobe)
  2. scan the probed lists: ivf_scan_naive, one block per (query, list)
  3. merge each query's nprobe partial top-K lists (merge.cu)

Only nprobe of the nlist lists are read, e.g. 16 / 1024 = 1.6% of the
database, at the cost of missing neighbours that fell into lists not probed
(recall < 1). nprobe trades recall for speed.

Scan modes (Phase 4)
  naive    one block per (query, probed list): ivf_scan.cu
  chunked  probed lists cut into `chunk`-vector work items, one block each
           (load balanced): ivf_scan_chunked.cu
`with_mode()` gives a second engine over the same index, so both modes are
compared on identical data. `search(..., instrument=True)` records the SM
timeline of the scan kernel in `last_timeline` (see instrument/timeline.py).
"""
from __future__ import annotations

import copy
import time

import cupy as cp
import numpy as np

from engine import ops
from engine.fused import fused_search
from engine.kmeans import assign_nearest, train_kmeans


class CudaIVF:
    device = "cuda"
    includes_transfer = False

    def __init__(self, nlist: int = 1024, nprobe: int = 16, train_size: int = 200_000,
                 niter: int = 20, seed: int = 1234, mode: str = "naive", chunk: int = 512):
        self.nlist, self.nprobe, self.train_size, self.niter, self.seed = nlist, nprobe, train_size, niter, seed
        self._set_mode(mode, chunk)
        self.last_profile: dict | None = None
        self.last_timeline: np.ndarray | None = None

    def _set_mode(self, mode: str, chunk: int) -> None:
        if mode not in ("naive", "chunked"):
            raise ValueError("mode must be 'naive' or 'chunked'")
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        self.mode, self.chunk = mode, chunk
        self.name = f"warprag-ivf-{mode}"

    def with_mode(self, mode: str, chunk: int | None = None) -> "CudaIVF":
        """Another engine sharing this index (no copy of the GPU arrays), with a different scan mode."""
        other = copy.copy(self)
        other._set_mode(mode, chunk or self.chunk)
        other.last_profile = other.last_timeline = None
        return other

    # ------------------------------------------------------------ build
    def build(self, xb) -> None:
        t0 = time.perf_counter()
        X = ops.as_f32(xb)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        sample = X[cp.asarray(np.sort(rng.choice(n, min(self.train_size, n), replace=False)))]
        self.centroids, self.kmeans_stats = train_kmeans(sample, self.nlist, self.niter, self.seed)
        self.cnorm = ops.row_norms(self.centroids)
        del sample
        t1 = time.perf_counter()

        assign, _ = assign_nearest(X, self.centroids, self.cnorm)
        counts = ops.ivf_count(assign, self.nlist)
        self.list_off = ops.exclusive_scan(counts)
        self.Xl, self.norm_l, self.ids = ops.ivf_scatter(X, ops.row_norms(X), assign, self.list_off)
        cp.cuda.Device().synchronize()
        t2 = time.perf_counter()
        self.list_sizes = cp.asnumpy(counts).astype(np.int64)
        self.build_stats = {"train_s": t1 - t0, "assign_scatter_s": t2 - t1, "build_s": t2 - t0,
                            **{f"kmeans_{k}": v for k, v in self.kmeans_stats.items()
                               if k in ("n_train", "niter")}}

    def set_nprobe(self, nprobe: int) -> None:
        self.nprobe = nprobe

    def list_size_stats(self) -> dict:
        s = self.list_sizes
        return {"nlist": len(s), "mean": float(s.mean()), "std": float(s.std()), "min": int(s.min()),
                "max": int(s.max()), "max_over_mean": float(s.max() / max(s.mean(), 1e-9)),
                "empty": int((s == 0).sum())}

    # ------------------------------------------------------------ search
    def probe(self, Q: cp.ndarray, nprobe: int, with_dist: bool = False):
        """Coarse search: ids of the nprobe nearest centroids per query, (nq, nprobe) int32.
        with_dist=True also returns their distances (||c||^2 - 2 q.c, ascending; add ||q||^2 for L2)."""
        dist, probes = fused_search(Q, self.centroids, self.cnorm, nprobe)
        probes = cp.ascontiguousarray(probes)
        return (dist, probes) if with_dist else probes

    def scan(self, Q: cp.ndarray, probes: cp.ndarray, K: int, instrument: bool = False):
        """Scan the lists in `probes` (nq, P; -1 = skip) and merge per query.
        Returns D (nq, K) WITHOUT ||q||^2, I (nq, K), the timeline (or None) and the block count."""
        nq, p = probes.shape
        if self.mode == "naive":
            pd, pi, tl = ops.ivf_scan_naive(Q, self.Xl, self.norm_l, self.ids, self.list_off, probes, K,
                                            instrument)
            D, I = (pd[:, 0, :], pi[:, 0, :]) if p == 1 else ops.merge_uniform(pd, pi, K)
            return D, I, tl, nq * p
        items = ops.make_work_items(probes, self.list_off, self.chunk)
        pd, pi, tl = ops.ivf_scan_chunked(Q, self.Xl, self.norm_l, self.ids, items, K, instrument)
        D, I = ops.merge_partials(pd, pi, items["query_off"], K)
        return D, I, tl, items["n_items"]

    def search(self, xq, k: int, nprobe: int | None = None, profile: bool = False,
               instrument: bool = False):
        """profile=True: per-stage times (CUDA events) in last_profile.
        instrument=True: per-block SM timeline of the scan kernel in last_timeline (numpy, n_blocks x 4)."""
        Q = ops.as_f32(xq)
        p = min(nprobe or self.nprobe, self.nlist)
        if p > ops.KS[-1]:
            raise ValueError(f"nprobe <= {ops.KS[-1]} supported (compiled top-K sizes)")
        K = ops.pick_K(k)
        marks = []

        def mark(name):
            if profile:
                ev = cp.cuda.Event()
                ev.record()
                marks.append((name, ev))

        mark("start")
        probes = self.probe(Q, p)
        mark("coarse")
        if self.mode == "naive":
            pd, pi, tl = ops.ivf_scan_naive(Q, self.Xl, self.norm_l, self.ids, self.list_off, probes, K,
                                            instrument)
            mark("scan")
            D, I = (pd[:, 0, :], pi[:, 0, :]) if p == 1 else ops.merge_uniform(pd, pi, K)
            n_blocks = Q.shape[0] * p
        else:
            items = ops.make_work_items(probes, self.list_off, self.chunk)
            mark("work_items")
            pd, pi, tl = ops.ivf_scan_chunked(Q, self.Xl, self.norm_l, self.ids, items, K, instrument)
            mark("scan")
            D, I = ops.merge_partials(pd, pi, items["query_off"], K)
            n_blocks = items["n_items"]
        D = D + ops.row_norms(Q)[:, None]
        mark("merge")
        if profile:
            marks[-1][1].synchronize()
            self.last_profile = {f"{name}_ms": cp.cuda.get_elapsed_time(a, b)
                                 for (_, a), (name, b) in zip(marks, marks[1:])}
            self.last_profile["blocks"] = n_blocks
        if instrument:
            self.last_timeline = cp.asnumpy(tl)
        return D[:, :k], I[:, :k]
