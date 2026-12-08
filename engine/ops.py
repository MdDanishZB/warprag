"""Thin Python launchers for the CUDA kernels in kernels/*.cu (CuPy arrays in, CuPy arrays out).

Each function picks the grid/block shape, converts scalars to the exact C
types the kernel expects (np.int32), and allocates outputs. The engines in
engine/brute.py (and later fused.py, ivf.py) are built only from these.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cupy as cp
import numpy as np

from baselines.common import to_cupy
from engine.cuda_loader import get_kernel, kernel_resources

KS = (1, 10, 16, 32, 64)  # compiled top-K sizes (template instantiations)
WARP = 32
THREADS = 256             # threads per block for warp-per-item kernels (8 warps)
TILE = 16                 # must match DT in distance.cu


def pick_K(k: int) -> int:
    """Smallest compiled K >= k."""
    for K in KS:
        if k <= K:
            return K
    raise ValueError(f"k={k} is larger than the largest compiled K ({KS[-1]})")


@lru_cache(maxsize=None)
def sm_count() -> int:
    return int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"])


def as_f32(x) -> cp.ndarray:
    return cp.ascontiguousarray(to_cupy(x, cp.float32))


def _warp_grid(n_warps: int) -> tuple:
    return ((n_warps * WARP + THREADS - 1) // THREADS,)


def _i32(v) -> np.int32:
    return np.int32(v)


# ---------------------------------------------------------------- distances
def row_norms(X: cp.ndarray) -> cp.ndarray:
    n, dim = X.shape
    out = cp.empty(n, dtype=cp.float32)
    if n:
        get_kernel("distance.cu", "row_norms")(_warp_grid(n), (THREADS,), (X, _i32(n), _i32(dim), out))
    return out


def l2_distance_tiled(Q: cp.ndarray, X: cp.ndarray, xnorm: cp.ndarray, D: cp.ndarray) -> None:
    """D (nq x nx, contiguous) = ||x||^2 - 2 q.x with the shared-memory tiled kernel."""
    nq, dim = Q.shape
    nx = X.shape[0]
    grid_y = math.ceil(nq / TILE)
    if grid_y > 65535:
        raise ValueError("too many queries in one call for the tiled kernel (max 1,048,560)")
    get_kernel("distance.cu", "l2_dist_tiled")(
        (math.ceil(nx / TILE), grid_y), (TILE, TILE),
        (Q, X, xnorm, _i32(nq), _i32(nx), _i32(dim), D))


_minus2_plus_norm = None


def l2_distance_cublas(Q: cp.ndarray, X: cp.ndarray, xnorm: cp.ndarray, D: cp.ndarray) -> None:
    """Same result as l2_distance_tiled, with the q.x product done by cuBLAS SGEMM."""
    global _minus2_plus_norm
    if _minus2_plus_norm is None:
        _minus2_plus_norm = cp.ElementwiseKernel(
            "raw float32 xnorm, int32 nx", "float32 d",
            "d = xnorm[i % nx] - 2.0f * d", "wr_minus2_plus_norm")
    cp.matmul(Q, X.T, out=D)
    _minus2_plus_norm(xnorm, _i32(X.shape[0]), D)


# ---------------------------------------------------------------- top-k
def choose_nsplit(nrows: int, ncols: int, min_cols: int = 256) -> int:
    """Splits per row so that rows * splits fills every SM with warps (32 per SM)."""
    target = sm_count() * 32
    if nrows >= target:
        return 1
    return max(1, min(math.ceil(target / nrows), ncols // min_cols))


def topk_rows(D: cp.ndarray, K: int, pd: cp.ndarray, pi: cp.ndarray, *, nsplit: int = 1,
              id_offset: int = 0, part_base: int = 0, total_parts: int = 1) -> None:
    """Warp-select top-K of each row of D (nrows x ncols, contiguous) into partial lists."""
    nrows, ncols = D.shape
    get_kernel("topk.cu", f"topk_rows<{K}>")(
        _warp_grid(nrows * nsplit), (THREADS,),
        (D, _i32(nrows), _i32(ncols), _i32(nsplit), _i32(id_offset), _i32(part_base),
         _i32(total_parts), pd, pi))


def merge_partials(pd: cp.ndarray, pi: cp.ndarray, offsets: cp.ndarray, K: int, kin: int | None = None):
    """Query q's partial lists are offsets[q]..offsets[q+1]-1 (each `kin` long). Returns (nq,K) D, I."""
    nq = offsets.shape[0] - 1
    kin = K if kin is None else kin
    out_d = cp.empty((nq, K), dtype=cp.float32)
    out_i = cp.empty((nq, K), dtype=cp.int32)
    get_kernel("merge.cu", f"merge_partials<{K}>")(
        _warp_grid(nq), (THREADS,),
        (pd, pi, cp.ascontiguousarray(offsets, dtype=cp.int32), _i32(nq), _i32(kin), out_d, out_i))
    return out_d, out_i


def merge_uniform(pd: cp.ndarray, pi: cp.ndarray, K: int):
    """Merge when every query has the same number of partial lists: pd is (nq, parts, K)."""
    nq, parts = pd.shape[0], pd.shape[1]
    offsets = cp.arange(nq + 1, dtype=cp.int32) * parts
    return merge_partials(pd, pi, offsets, K)


# ---------------------------------------------------------------- fused distance + top-k (Phase 2)
FUSED_Q8 = 8       # queries per block in fused_topk_q8 (= warps per block)
MAX_FUSED_DIM = 1024
# Both values below were measured on the T4 with `run_bench --sections fused_tune`
# (results/sift1m/fused_variants.csv, fused_small_db.csv).
#
# Batches below FUSED_SMALL_BATCH use fused_topk_q1. Measured: q1 wins at 1-3 queries,
# q8 from 4. q1 nominally reads the database once per query, but blocks of different
# queries for the same segment run side by side (blockIdx.x = query), so the second
# read mostly hits L2. q8 at tiny batches leaves 8-B of its 8 warps idle and pays two
# __syncthreads per 64-dim chunk, so it is latency-bound rather than bandwidth-bound.
FUSED_SMALL_BATCH = 4
# Shortest database segment per block. Measured on a 100k x 384 database at batch 1:
# 4096 (25 blocks) was fastest; more, shorter segments add block-merge and final-merge
# work that outweighs the extra parallelism at sub-millisecond kernel times.
MIN_SEG = 4096


def choose_nseg(query_blocks: int, nx: int, min_seg: int = MIN_SEG, blocks_per_sm: int = 8) -> int:
    """Database segments so that query_blocks * segments fills every SM several times over,
    without making segments shorter than `min_seg` vectors."""
    target = sm_count() * blocks_per_sm
    if query_blocks >= target:
        return 1
    return max(1, min(math.ceil(target / query_blocks), math.ceil(nx / min_seg)))


def fused_topk(Q: cp.ndarray, X: cp.ndarray, xnorm: cp.ndarray, K: int, *,
               variant: str | None = None, nseg: int | None = None,
               small_batch: int = FUSED_SMALL_BATCH, min_seg: int = MIN_SEG):
    """Fused distance + top-K. Returns (D, I), each (nq, K); D excludes the ||q||^2 term.

    variant "q1" (one query per block) or "q8" (8 queries per block); default:
    q1 when nq < small_batch, else q8.
    """
    nq, dim = Q.shape
    nx = X.shape[0]
    if dim > MAX_FUSED_DIM:
        raise ValueError(f"fused kernel supports dim <= {MAX_FUSED_DIM}")
    variant = variant or ("q1" if nq < small_batch else "q8")
    qblocks = nq if variant == "q1" else math.ceil(nq / FUSED_Q8)
    nseg = nseg or choose_nseg(qblocks, nx, min_seg)
    seg_len = math.ceil(nx / nseg)
    nseg = math.ceil(nx / seg_len)
    if nseg > 65535:
        raise ValueError("too many segments")
    pd = cp.empty((nq, nseg, K), dtype=cp.float32)
    pi = cp.empty((nq, nseg, K), dtype=cp.int32)
    smem = 4 * dim * (1 if variant == "q1" else FUSED_Q8)
    get_kernel("fused_topk.cu", f"fused_topk_{variant}<{K}>")(
        (qblocks, nseg), (THREADS,),
        (Q, X, xnorm, _i32(nq), _i32(nx), _i32(dim), _i32(seg_len), _i32(nseg), pd, pi),
        shared_mem=smem)
    if nseg == 1:
        return pd[:, 0, :], pi[:, 0, :]
    return merge_uniform(pd, pi, K)


# ---------------------------------------------------------------- k-means + IVF build (Phase 3)
def kmeans_update(X: cp.ndarray, assign: cp.ndarray, C: cp.ndarray) -> cp.ndarray:
    """One Lloyd update in place on C. Returns the per-cluster counts (int32)."""
    n, dim = X.shape
    nlist = C.shape[0]
    sums = cp.zeros((nlist, dim), dtype=cp.float32)
    counts = cp.zeros(nlist, dtype=cp.int32)
    get_kernel("kmeans.cu", "kmeans_accumulate")(
        _warp_grid(n), (THREADS,), (X, assign, _i32(n), _i32(dim), sums, counts))
    total = nlist * dim
    get_kernel("kmeans.cu", "kmeans_divide")(
        ((total + THREADS - 1) // THREADS,), (THREADS,), (C, sums, counts, _i32(nlist), _i32(dim)))
    return counts


def ivf_count(assign: cp.ndarray, nlist: int) -> cp.ndarray:
    n = assign.shape[0]
    counts = cp.zeros(nlist, dtype=cp.int32)
    get_kernel("ivf_build.cu", "ivf_count")(((n + THREADS - 1) // THREADS,), (THREADS,),
                                             (assign, _i32(n), counts))
    return counts


def exclusive_scan(x: cp.ndarray) -> cp.ndarray:
    """out[0..n) = exclusive prefix sum of x (int32), out[n] = total. Hand-written single-block scan."""
    n = x.shape[0]
    out = cp.empty(n + 1, dtype=cp.int32)
    get_kernel("ivf_build.cu", "exclusive_scan_1block")((1,), (1024,),
                                                         (cp.ascontiguousarray(x, dtype=cp.int32), _i32(n), out))
    return out


def ivf_scatter(X: cp.ndarray, xnorm: cp.ndarray, assign: cp.ndarray, offsets: cp.ndarray):
    """Reorder X so every list is contiguous. Returns (Xl, norm_l, ids)."""
    n, dim = X.shape
    nlist = offsets.shape[0] - 1
    Xl = cp.empty_like(X)
    norm_l = cp.empty(n, dtype=cp.float32)
    ids = cp.empty(n, dtype=cp.int32)
    cursor = cp.zeros(nlist, dtype=cp.int32)
    get_kernel("ivf_build.cu", "ivf_scatter")(
        _warp_grid(n), (THREADS,),
        (X, xnorm, assign, offsets, cursor, _i32(n), _i32(dim), Xl, norm_l, ids))
    return Xl, norm_l, ids


# ---------------------------------------------------------------- IVF search (Phase 3)
SCAN_WARPS = 4  # must match ivf_scan.cu


_dummy_tl = None


def _timeline(nblocks: int, instrument: bool) -> cp.ndarray:
    """Per-block records [smid, start ns, end ns, nvec] (uint64), or a 1-record dummy when off."""
    global _dummy_tl
    if instrument:
        return cp.zeros((max(nblocks, 1), 4), dtype=cp.uint64)
    if _dummy_tl is None:
        _dummy_tl = cp.zeros((1, 4), dtype=cp.uint64)
    return _dummy_tl


def _tf(flag: bool) -> str:
    return "true" if flag else "false"


def ivf_scan_naive(Q: cp.ndarray, Xl: cp.ndarray, norm_l: cp.ndarray, ids: cp.ndarray,
                   list_off: cp.ndarray, probes: cp.ndarray, K: int, instrument: bool = False):
    """One block per (query, probed list). Returns pd, pi (nq, nprobe, K) and the timeline (or None)."""
    nq, dim = Q.shape
    nprobe = probes.shape[1]
    pd = cp.empty((nq, nprobe, K), dtype=cp.float32)
    pi = cp.empty((nq, nprobe, K), dtype=cp.int32)
    tl = _timeline(nq * nprobe, instrument)
    if nq * nprobe:
        get_kernel("ivf_scan.cu", f"ivf_scan_naive<{K}, {_tf(instrument)}>")(
            (nq * nprobe,), (SCAN_WARPS * WARP,),
            (Q, Xl, norm_l, ids, list_off, cp.ascontiguousarray(probes, dtype=cp.int32),
             _i32(nprobe), _i32(dim), pd, pi, tl),
            shared_mem=4 * dim)
    return pd, pi, (tl if instrument else None)


# ---------------------------------------------------------------- chunked IVF scan (Phase 4)
def make_work_items(probes: cp.ndarray, list_off: cp.ndarray, chunk: int) -> dict:
    """Cut every probed list into chunks of `chunk` vectors: count -> exclusive scan -> fill, on the GPU.

    Returns item_q / item_b / item_e (one entry per work item), query_off (nq+1: query q owns
    items query_off[q] .. query_off[q+1]-1) and n_items. Reading n_items is one host sync.
    """
    nq, nprobe = probes.shape
    npairs = nq * nprobe
    probes = cp.ascontiguousarray(probes, dtype=cp.int32)
    grid = ((npairs + THREADS - 1) // THREADS,)
    nch = cp.empty(npairs, dtype=cp.int32)
    get_kernel("ivf_scan_chunked.cu", "count_chunks")(grid, (THREADS,),
                                                     (probes, list_off, _i32(npairs), _i32(chunk), nch))
    item_off = exclusive_scan(nch)
    n_items = int(item_off[-1])
    item_q, item_b, item_e = (cp.empty(max(n_items, 1), dtype=cp.int32) for _ in range(3))
    get_kernel("ivf_scan_chunked.cu", "fill_work_items")(
        grid, (THREADS,),
        (probes, list_off, item_off, _i32(npairs), _i32(nprobe), _i32(chunk), item_q, item_b, item_e))
    return {"item_q": item_q, "item_b": item_b, "item_e": item_e, "n_items": n_items,
            "query_off": cp.ascontiguousarray(item_off[::nprobe])}


def ivf_scan_chunked(Q: cp.ndarray, Xl: cp.ndarray, norm_l: cp.ndarray, ids: cp.ndarray,
                     items: dict, K: int, instrument: bool = False):
    """One block per work item (chunk). Returns pd, pi (n_items, K) and the timeline (or None)."""
    dim = Q.shape[1]
    n = items["n_items"]
    pd = cp.empty((max(n, 1), K), dtype=cp.float32)
    pi = cp.empty((max(n, 1), K), dtype=cp.int32)
    tl = _timeline(n, instrument)
    if n:
        get_kernel("ivf_scan_chunked.cu", f"ivf_scan_chunked<{K}, {_tf(instrument)}>")(
            (n,), (SCAN_WARPS * WARP,),
            (Q, Xl, norm_l, ids, items["item_q"], items["item_b"], items["item_e"], _i32(dim),
             pd, pi, tl),
            shared_mem=4 * dim)
    return pd, pi, (tl[:n] if instrument else None)


# ---------------------------------------------------------------- diagnostics
def topk_resources() -> list[dict]:
    """Registers / local memory per compiled K. local_size_bytes > 0 means the queue spilled."""
    rows = []
    for K in KS:
        for fname, name in (("topk.cu", f"topk_rows<{K}>"), ("merge.cu", f"merge_partials<{K}>"),
                            ("fused_topk.cu", f"fused_topk_q1<{K}>"),
                            ("fused_topk.cu", f"fused_topk_q8<{K}>"),
                            ("ivf_scan.cu", f"ivf_scan_naive<{K}, false>"),
                            ("ivf_scan_chunked.cu", f"ivf_scan_chunked<{K}, false>")):
            rows.append({"kernel": name, "K": K, **kernel_resources(get_kernel(fname, name))})
    for fname, name in (("distance.cu", "l2_dist_tiled"), ("distance.cu", "row_norms")):
        rows.append({"kernel": name, "K": None, **kernel_resources(get_kernel(fname, name))})
    return rows


# ---------------------------------------------------------------- learned search policy (Contribution C)
class GpuTrees:
    """Exported gradient-boosted trees (bench.adaptive_common.export_* format) on the GPU."""

    def __init__(self, trees: dict):
        self.init = np.float32(trees["init"])
        self.n_features = int(trees["n_features"])
        self.roots = cp.asarray(trees["roots"], dtype=cp.int32)
        self.feature = cp.asarray(trees["feature"], dtype=cp.int32)
        self.threshold = cp.asarray(trees["threshold"], dtype=cp.float32)
        self.left = cp.asarray(trees["left"], dtype=cp.int32)
        self.right = cp.asarray(trees["right"], dtype=cp.int32)
        self.value = cp.asarray(trees["value"], dtype=cp.float32)


def tree_predict(X: cp.ndarray, trees: GpuTrees) -> cp.ndarray:
    """X: (n, F) float32 features -> (n,) float32 predictions, one thread per row."""
    X = cp.ascontiguousarray(X, dtype=cp.float32)
    n, f = X.shape
    if f != trees.n_features:
        raise ValueError(f"model expects {trees.n_features} features, got {f}")
    out = cp.empty(n, dtype=cp.float32)
    if n:
        get_kernel("tree_predict.cu", "tree_predict")(
            ((n + THREADS - 1) // THREADS,), (THREADS,),
            (X, _i32(n), _i32(f), trees.roots, _i32(trees.roots.size), trees.feature, trees.threshold,
             trees.left, trees.right, trees.value, trees.init, out))
    return out


def gain_policy(Q: cp.ndarray, dc: cp.ndarray, probes: cp.ndarray, p1: int, d1: cp.ndarray, dk: cp.ndarray,
                qn: cp.ndarray, sizes: cp.ndarray, radius: cp.ndarray, subs: cp.ndarray, snorm: cp.ndarray,
                n_sub: int, trees: GpuTrees, lam: float, debug: bool = False):
    """Fused learned policy (kernels/adaptive_policy.cu), one block per query.
    Returns m (nq,) int32 = lists each query scans in total; with debug=True also the features
    (nq, P - p1, 26) and predicted gains (nq, P - p1) it used."""
    nq, dim = Q.shape
    P = probes.shape[1]
    nc = P - p1
    if not (0 < p1 < P <= 64):
        raise ValueError("need 0 < p1 < P <= 64")
    m = cp.empty(nq, dtype=cp.int32)
    feats = cp.empty((nq, nc, 26) if debug else (1,), dtype=cp.float32)
    gains = cp.empty((nq, nc) if debug else (1,), dtype=cp.float32)
    if nq:
        f32 = lambda a: cp.ascontiguousarray(a, dtype=cp.float32)  # noqa: E731
        get_kernel("adaptive_policy.cu", "gain_policy")(
            (nq,), (64,),
            (f32(Q), _i32(dim), f32(dc), cp.ascontiguousarray(probes, dtype=cp.int32), _i32(P), _i32(p1),
             f32(d1), f32(dk), f32(qn), cp.ascontiguousarray(sizes, dtype=cp.int32), f32(radius),
             f32(subs), f32(snorm), _i32(n_sub),
             trees.roots, _i32(trees.roots.size), trees.feature, trees.threshold, trees.left, trees.right,
             trees.value, trees.init, np.float32(lam), m, _i32(int(debug)), feats, gains),
            shared_mem=4 * dim)
    return (m, feats, gains) if debug else m
