"""CUDA Graphs for single-query latency (Phase 5).

A search call launches several small kernels (coarse search, scan, merge,
norms) and does some Python work between them. At batch 1 the kernels
themselves take tens of microseconds, so launch and Python overhead is a
large share of the latency. A CUDA Graph records the whole sequence once and
replays it with a single launch.

    g = GraphedSearch(engine, k=10, batch=1)   # warm-up + capture
    g.set_queries(q)                           # copy new queries into the fixed input buffer
    D, I = g.replay()                          # one launch for the whole search

What a graph removes: per-kernel launch cost and the Python between launches.
What it does not remove: the kernels' own run time.

Rules that make capture work:
  * the input lives in one fixed buffer that the graph reads on every replay
    (set_queries copies new queries into it), and the outputs are fixed
    buffers that every replay overwrites;
  * nothing in the captured search may wait for the GPU or read a GPU value
    on the host. The chunked IVF scan reads its work-item count on the host,
    so it cannot be captured (capture fails with an error); naive IVF and the
    fused brute force can;
  * memory allocated during capture comes from a private memory pool owned by
    this object, so buffers the graph writes on replay are never handed out
    to anything else.
"""
from __future__ import annotations

import cupy as cp

from engine import ops


class GraphedSearch:
    def __init__(self, searcher, k: int, batch: int = 1, dim: int | None = None, warmup: int = 3):
        dim = dim or searcher_dim(searcher)
        self.searcher, self.k, self.batch = searcher, k, batch
        self.name = f"{searcher.name}+graph"
        self.device = "cuda"
        self.includes_transfer = False
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pool = cp.cuda.MemoryPool()
        with cp.cuda.using_allocator(self.pool.malloc), self.stream:
            self.xq = cp.zeros((batch, dim), dtype=cp.float32)
            for _ in range(warmup):  # compiles kernels, fills the private pool
                searcher.search(self.xq, k)
            self.stream.synchronize()
            self.stream.begin_capture()
            try:
                self.out = searcher.search(self.xq, k)
            finally:
                self.graph = self.stream.end_capture()

    def set_queries(self, xq) -> None:
        # self.stream is non-blocking: it does NOT wait for work queued on other streams. So
        # (1) make it wait for whatever the caller has queued so far (e.g. the kernel that
        # produced xq), and (2) do the host->GPU upload on self.stream itself. Without this
        # the copy below can read the queries before they have arrived (a race that showed
        # up at batch 4 on the T4).
        self.stream.wait_event(cp.cuda.get_current_stream().record())
        with self.stream:
            q = ops.as_f32(xq)
            if q.shape != self.xq.shape:
                raise ValueError(f"graph was captured for queries of shape {self.xq.shape}, got {q.shape}")
            self.xq[...] = q

    def replay(self):
        """Launch the graph. The outputs are ready once self.stream is synchronized
        (or for work queued on self.stream afterwards)."""
        self.graph.launch(self.stream)
        return self.out

    def search(self, xq, k: int):
        """Same interface as the other engines (for the benchmark helpers)."""
        if k != self.k:
            raise ValueError(f"graph was captured for k={self.k}")
        self.set_queries(xq)
        out = self.replay()
        self.stream.synchronize()
        return out


def searcher_dim(searcher) -> int:
    for attr in ("xb", "Xl", "centroids"):
        if hasattr(searcher, attr):
            return int(getattr(searcher, attr).shape[1])
    raise ValueError("cannot tell the vector dimension; pass dim=")
