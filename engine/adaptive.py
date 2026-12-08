"""Contribution C: query-adaptive IVF search on the GPU (two rounds, learned per-query budget).

    coarse   one fused top-P centroid search (P = p_max), distances kept
    round 1  every query scans its p1 nearest lists (chunked, balanced)
    policy   decides m[q] = total lists query q scans (>= p1)
               Fixed(m)        today's IVF: the same m for every query
               RatioRule(tau)  no-ML rule: lists whose centroid is closer than tau * round-1 k-th distance
               Gain(model,lam) learned: predicted true neighbours per candidate list; each query scans
                               the prefix maximising  predicted neighbours - lam * vectors scanned
               Planned(m)      a given per-query m (oracle / tests)
    round 2  lists p1..m[q]-1 of every query: the per-query work differs, so the chunked work-list
             scheduler (Phase 4) keeps the SMs evenly loaded; round2="naive" gives the unbalanced
             baseline (one block per (query, list), empty ones exit at once)
    merge    round-1 and round-2 top-K per query

Everything stays on the GPU (features in CuPy, trees in kernels/tree_predict.cu). Reading the number
of round-2 work items is one host sync, as in the chunked IVF.
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np

from bench.adaptive_common import (LIST_FEATURES, PAIR_FEATURES, features, gain_m, list_features,
                                   pair_features)
from engine import ops
from engine.ivf import CudaIVF

MODEL_FEATURES = [*PAIR_FEATURES, *LIST_FEATURES]


# ------------------------------------------------------------------ policies
class Fixed:
    needs_features = False

    def __init__(self, m: int):
        self.m, self.name, self.param = int(m), "fixed", int(m)

    def __call__(self, ctx) -> cp.ndarray:
        return cp.full(ctx.nq, min(max(self.m, ctx.p1), ctx.P), dtype=cp.int32)


class Planned:
    needs_features = False

    def __init__(self, m):
        self.m, self.name, self.param = cp.asarray(m, dtype=cp.int32), "planned", -1

    def __call__(self, ctx) -> cp.ndarray:
        return cp.clip(self.m[:ctx.nq], ctx.p1, ctx.P).astype(cp.int32)


class RatioRule:
    needs_features = False

    def __init__(self, tau: float):
        self.tau, self.name, self.param = float(tau), "ratio", float(tau)

    def __call__(self, ctx) -> cp.ndarray:
        n = (ctx.dc < self.tau * ctx.dk[:, None]).sum(axis=1)
        return cp.clip(n, ctx.p1, ctx.P).astype(cp.int32)


class Gain:
    needs_features = True

    def __init__(self, model: dict | str | Path, lam: float):
        if not isinstance(model, dict):
            model = json.loads(Path(model).read_text())
        if model.get("features") != MODEL_FEATURES:
            raise ValueError("model was trained on a different feature set")
        self.model, self.lam, self.name, self.param = model, float(lam), "gain", float(lam)
        self.k = int(model.get("k", 10))  # features use the k-th distance of the k the model was trained on
        self.trees = ops.GpuTrees(model["trees"])

    def with_lam(self, lam: float) -> "Gain":
        g = object.__new__(Gain)
        g.__dict__.update(self.__dict__)
        g.lam, g.param = float(lam), float(lam)
        return g

    def __call__(self, ctx) -> cp.ndarray:
        if ctx.p1 != self.model["p1"]:
            raise ValueError(f"model trained with p1={self.model['p1']}, engine uses p1={ctx.p1}")
        e = ctx.eng
        if e.fused_policy:  # one kernel: features + trees + prefix scan (kernels/adaptive_policy.cu)
            return ops.gain_policy(ctx.Q, ctx.dc, ctx.probes, ctx.p1, ctx.d1, ctx.dk, ctx.qn, e.sizes_gpu,
                                   e.radius, e.subs, e.snorm, e.n_sub, self.trees, self.lam)
        X = ctx.pair_X()
        g = ops.tree_predict(X.reshape(-1, X.shape[2]), self.trees).reshape(ctx.nq, -1)
        g = cp.clip(g, 0, 10)
        return gain_m(g, ctx.sizes_r, self.lam, ctx.p1, ctx.P, xp=cp).astype(cp.int32)


# ------------------------------------------------------------------ per-query context
class _Ctx:
    """What a policy may look at after round 1 (all CuPy, true squared L2 distances).
    Everything is computed on first use, so a cheap policy pays only for what it reads."""

    def __init__(self, eng, Q, qn, dc, probes, D1, I1, k):
        self.eng, self.Q, self.qn, self.dc, self.probes = eng, Q, qn, dc, probes
        self.nq, self.P, self.p1, self.k = Q.shape[0], probes.shape[1], eng.p1, k
        self._D1, self._I1 = D1, I1

    @cached_property
    def d1(self):
        return cp.where(self._I1[:, 0] >= 0, self._D1[:, 0] + self.qn, cp.inf).astype(cp.float32)

    @cached_property
    def dk(self):
        k = self.k
        return cp.where(self._I1[:, k - 1] >= 0, self._D1[:, k - 1] + self.qn, cp.inf).astype(cp.float32)

    @cached_property
    def sizes_r(self):
        return self.eng.sizes_gpu[self.probes]

    @cached_property
    def nvec1(self):
        return self.sizes_r[:, :self.p1].sum(axis=1)

    def query_X(self):
        return features(cp, self.dc, self.d1, self.dk, self.nvec1, self.qn, self.p1)

    def pair_X(self):
        """(nq, P - p1, 26) features for every candidate list of every query."""
        e = self.eng
        Xq = self.query_X()
        XP = pair_features(cp, Xq, self.dc, self.dk, self.sizes_r, self.p1)
        sub = e.submin(self.Q, self.qn, self.probes)
        XL = list_features(cp, self.dc, self.dk, e.radius[self.probes], sub, self.p1)
        return cp.concatenate([XP, XL], axis=2)


# ------------------------------------------------------------------ engine
class AdaptiveIVF:
    """Two-round query-adaptive search on top of a built CudaIVF (the index is shared, not copied)."""
    device = "cuda"
    includes_transfer = False

    def __init__(self, base: CudaIVF, policy=None, p1: int = 2, p_max: int = 64, round2: str = "chunked",
                 n_sub: int = 8, sub_iter: int = 10):
        if round2 not in ("chunked", "naive"):
            raise ValueError("round2 must be 'chunked' or 'naive'")
        self.base, self.policy, self.p1, self.p_max = base, policy or Fixed(16), int(p1), int(p_max)
        self.round2, self.n_sub, self.sub_iter = round2, int(n_sub), int(sub_iter)
        self.fused_policy = True  # False: the learned policy runs as separate CuPy kernels (reference)
        self.name = "warprag-ivf-adaptive" + ("" if round2 == "chunked" else "-naive")
        self.last_m = None
        self.last_profile = {}
        self.last_timeline = None
        self._summ = None
        if getattr(base, "centroids", None) is not None:
            self._prepare()

    # -------------------------------------------------- build / shared state
    def build(self, xb):
        if getattr(self.base, "centroids", None) is None:
            self.base.build(xb)
        self._prepare()
        return self

    def _prepare(self):
        b = self.base
        self.P = min(self.p_max, b.nlist, ops.KS[-1])
        if self.p1 >= self.P:
            raise ValueError("p1 must be smaller than p_max")
        self.r1 = b.with_mode("chunked")
        self.r2 = b.with_mode(self.round2)
        self.sizes_gpu = cp.diff(b.list_off).astype(cp.int32)
        if self._summ is None:
            self._summ = list_summaries(b, self.n_sub, self.sub_iter)
        self.radius, self.subs, self.snorm = self._summ

    def with_policy(self, policy, round2: str | None = None, fused: bool | None = None) -> "AdaptiveIVF":
        """Same index and list summaries, different policy (and/or round-2 mode, fused policy kernel)."""
        e = object.__new__(AdaptiveIVF)
        e.__dict__.update(self.__dict__)
        e.policy = policy
        if fused is not None:
            e.fused_policy = bool(fused)
        if round2 is not None and round2 != self.round2:
            e.round2 = round2
            e.name = "warprag-ivf-adaptive" + ("" if round2 == "chunked" else "-naive")
            e.r2 = self.base.with_mode(round2)
        e.last_m, e.last_profile, e.last_timeline = None, {}, None
        return e

    def submin(self, Q, qn, probes, batch: int = 1024) -> cp.ndarray:
        """(nq, P) squared distance from each query to the nearest sub-centroid of each probed list."""
        nlist, n_sub = self.base.nlist, self.n_sub
        out = cp.empty(probes.shape, dtype=cp.float32)
        for s in range(0, Q.shape[0], batch):
            q = Q[s:s + batch]
            d = qn[s:s + batch, None] - 2 * (q @ self.subs.T) + self.snorm[None, :]
            d = d.reshape(q.shape[0], nlist, n_sub).min(axis=2)
            out[s:s + batch] = cp.take_along_axis(d, probes[s:s + batch].astype(cp.int64), axis=1)
        return out

    # -------------------------------------------------- search
    def search(self, xq, k: int, profile: bool = False, instrument: bool = False):
        Q = ops.as_f32(xq)
        kf = getattr(self.policy, "k", k)  # the k a learned policy's features expect
        K = ops.pick_K(max(k, kf))
        marks = []

        def mark(name):
            if profile:
                ev = cp.cuda.Event()
                ev.record()
                marks.append((name, ev))

        mark("start")
        qn = ops.row_norms(Q)
        dist, probes = self.base.probe(Q, self.P, with_dist=True)
        dc = dist + qn[:, None]
        mark("coarse")
        D1, I1, _, _ = self.r1.scan(Q, probes[:, :self.p1], K)
        mark("round1")
        ctx = _Ctx(self, Q, qn, dc, probes, D1, I1, kf)
        m = self.policy(ctx)
        self.last_m = m
        mark("policy")
        cols = cp.arange(self.P, dtype=cp.int32)[None, :]
        keep = (cols >= self.p1) & (cols < m[:, None])
        probes2 = cp.where(keep, probes, -1).astype(cp.int32)
        D2, I2, tl, n_blocks = self.r2.scan(Q, probes2, K, instrument)
        mark("round2")
        D, I = ops.merge_uniform(cp.stack([D1, D2], axis=1), cp.stack([I1, I2], axis=1), K)
        D = D + qn[:, None]
        mark("merge")
        if profile:
            marks[-1][1].synchronize()
            self.last_profile = {f"{name}_ms": cp.cuda.get_elapsed_time(a, b)
                                 for (_, a), (name, b) in zip(marks, marks[1:])}
            self.last_profile["round2_blocks"] = n_blocks
        if instrument:
            self.last_timeline = cp.asnumpy(tl) if tl is not None else np.zeros((0, 4), np.uint64)
        return D[:, :k], I[:, :k]

    def context(self, xq, k: int) -> _Ctx:
        """Coarse + round 1 only: what the policy sees (used to build training data)."""
        Q = ops.as_f32(xq)
        qn = ops.row_norms(Q)
        dist, probes = self.base.probe(Q, self.P, with_dist=True)
        D1, I1, _, _ = self.r1.scan(Q, probes[:, :self.p1], ops.pick_K(k))
        return _Ctx(self, Q, qn, dist + qn[:, None], probes, D1, I1, k)

    def list_of_vector(self) -> cp.ndarray:
        """(N,) list id of every database vector (by original id)."""
        b = self.base
        out = cp.empty(b.ids.shape[0], dtype=cp.int32)
        out[b.ids] = row_lists(b.list_off, b.ids.shape[0]).astype(cp.int32)
        return out

    def work(self, xq, k: int) -> dict:
        """Lists and vectors each query scans under the current policy (for reporting; not timed)."""
        Q = ops.as_f32(xq)
        self.search(Q, k)
        _, probes = self.base.probe(Q, self.P, with_dist=True)
        m = self.last_m
        cum = cp.cumsum(self.sizes_gpu[probes], axis=1)
        vec = cp.take_along_axis(cum, (m - 1)[:, None].astype(cp.int64), axis=1)[:, 0]
        return {"lists": cp.asnumpy(m), "vectors": cp.asnumpy(vec)}


# ------------------------------------------------------------------ per-list summaries
def row_lists(list_off: cp.ndarray, n: int) -> cp.ndarray:
    """(n,) list id of every row of the list-ordered layout: list l owns rows list_off[l]..list_off[l+1]-1.
    (cp.repeat cannot take a CuPy array of counts, so use a sorted search over the offsets.)"""
    return cp.searchsorted(list_off[1:], cp.arange(n, dtype=list_off.dtype), side="right").astype(cp.int64)


def list_summaries(ivf: CudaIVF, n_sub: int = 8, niter: int = 10, chunk: int = 32768):
    """Per list: 90th-percentile member distance to the centroid (radius, (nlist,)) and n_sub
    sub-centroids from a batched Lloyd k-means run inside every list at once ((nlist*n_sub, d))."""
    Xl, off, C = ivf.Xl, ivf.list_off, ivf.centroids
    nlist, d = C.shape
    sizes = cp.diff(off).astype(cp.int64)
    N = Xl.shape[0]
    row_list = row_lists(off, N)

    # radius: sort member distances inside each list, take the 90th percentile
    dist = cp.sqrt(cp.maximum(((Xl - C[row_list]) ** 2).sum(axis=1), 0))
    key = row_list.astype(cp.float64) * (float(dist.max()) + 1.0) + dist.astype(cp.float64)
    sd = dist[cp.argsort(key)]
    pos = off[:-1].astype(cp.int64) + cp.floor(0.9 * cp.maximum(sizes - 1, 0)).astype(cp.int64)
    radius = cp.where(sizes > 0, sd[cp.minimum(pos, max(N - 1, 0))], 0).astype(cp.float32)

    # sub-centroids: start from members spread through each list, then Lloyd iterations
    s = cp.arange(n_sub, dtype=cp.int64)[None, :]
    start = off[:-1].astype(cp.int64)[:, None]
    pick = start + cp.where(sizes[:, None] > 0, (s * sizes[:, None]) // n_sub, 0)
    pick = cp.minimum(pick, max(N - 1, 0))
    subs = cp.where((sizes > 0)[:, None, None], Xl[pick], C[:, None, :]).astype(cp.float32)
    for _ in range(niter):
        flat = subs.reshape(nlist * n_sub, d)
        snorm = (flat ** 2).sum(axis=1)
        assign = cp.empty(N, dtype=cp.int64)
        for a in range(0, N, chunk):
            x = Xl[a:a + chunk]
            idx = row_list[a:a + chunk, None] * n_sub + s                   # (c, n_sub)
            dots = cp.einsum("cd,csd->cs", x, flat[idx])
            assign[a:a + chunk] = idx[cp.arange(x.shape[0]), (snorm[idx] - 2 * dots).argmin(axis=1)]
        sums = cp.zeros((nlist * n_sub, d), dtype=cp.float32)
        cupyx.scatter_add(sums, assign, Xl)
        cnt = cp.bincount(assign, minlength=nlist * n_sub).astype(cp.float32)
        new = sums / cp.maximum(cnt, 1)[:, None]
        subs = cp.where((cnt > 0)[:, None], new, flat).reshape(nlist, n_sub, d)
    flat = cp.ascontiguousarray(subs.reshape(nlist * n_sub, d))
    return radius, flat, (flat ** 2).sum(axis=1)
