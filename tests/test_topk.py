"""Phase 1: warp-select top-K and merge kernels against NumPy (GPU only).

Distances are compared, not ids: equal distances may legitimately come back
in a different order.
"""
import numpy as np
import pytest

from conftest import requires_cupy

pytestmark = requires_cupy

KS = (1, 10, 16, 32, 64)


def _run_topk(D_np, K, nsplit):
    import cupy as cp
    from engine import ops

    nrows = D_np.shape[0]
    pd = cp.empty((nrows, nsplit, K), dtype=cp.float32)
    pi = cp.empty((nrows, nsplit, K), dtype=cp.int32)
    ops.topk_rows(cp.asarray(D_np), K, pd, pi, nsplit=nsplit, total_parts=nsplit)
    Dk, Ik = ops.merge_uniform(pd, pi, K) if nsplit > 1 else (pd[:, 0], pi[:, 0])
    return cp.asnumpy(Dk), cp.asnumpy(Ik)


def _expected(D_np, K):
    ref = np.sort(D_np, axis=1)[:, :K]
    if ref.shape[1] < K:  # fewer candidates than K: the rest is padding
        pad = np.full((D_np.shape[0], K - ref.shape[1]), np.float32(3.402823466e38))
        ref = np.concatenate([ref, pad], axis=1)
    return ref


@pytest.mark.parametrize("K", KS)
@pytest.mark.parametrize("ncols", [1, 7, 31, 32, 33, 100, 1000, 5000])
def test_topk_single_split(K, ncols):
    rng = np.random.default_rng(K * 1000 + ncols)
    D = rng.standard_normal((70, ncols)).astype(np.float32)
    Dk, Ik = _run_topk(D, K, nsplit=1)
    assert np.array_equal(Dk, _expected(D, K))
    valid = Ik >= 0
    assert np.array_equal(np.take_along_axis(D, np.where(valid, Ik, 0), 1)[valid], Dk[valid])


@pytest.mark.parametrize("K", KS)
@pytest.mark.parametrize("nsplit", [2, 7, 64])
def test_topk_with_splits_and_merge(K, nsplit):
    rng = np.random.default_rng(K + nsplit)
    D = rng.standard_normal((5, 20_000)).astype(np.float32)
    Dk, Ik = _run_topk(D, K, nsplit)
    assert np.array_equal(Dk, _expected(D, K))
    assert np.array_equal(np.take_along_axis(D, Ik, 1), Dk)


def test_topk_with_many_ties():
    rng = np.random.default_rng(7)
    D = rng.integers(0, 5, (40, 3000)).astype(np.float32)  # only 5 distinct values
    Dk, Ik = _run_topk(D, 10, nsplit=4)
    assert np.array_equal(Dk, _expected(D, 10))
    assert np.array_equal(np.take_along_axis(D, Ik, 1), Dk)
    assert all(len(set(row)) == 10 for row in Ik)  # no id returned twice


def test_merge_variable_number_of_lists():
    import cupy as cp
    from engine import ops

    rng = np.random.default_rng(3)
    K = 10
    counts = np.array([0, 1, 3, 50, 2], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    lists = np.sort(rng.standard_normal((offsets[-1], K)).astype(np.float32), axis=1)
    ids = np.arange(lists.size, dtype=np.int32).reshape(lists.shape)
    Dk, Ik = ops.merge_partials(cp.asarray(lists), cp.asarray(ids), cp.asarray(offsets), K)
    Dk, Ik = cp.asnumpy(Dk), cp.asnumpy(Ik)
    for q, (b, e) in enumerate(zip(offsets[:-1], offsets[1:])):
        cand = lists[b:e].ravel()
        exp = _expected(cand[None, :], K)[0] if cand.size else np.full(K, np.float32(3.402823466e38))
        assert np.array_equal(Dk[q], exp)
    assert (Ik[0] == -1).all()  # query with no lists gets padding


def test_topk_queue_stays_in_registers():
    """Spill check: K <= 32 queues must not use local memory (K=64 is reported only)."""
    from engine import ops

    for r in ops.topk_resources():
        print(r)
        if r["kernel"].startswith("topk_rows") and r["K"] <= 32 and "local_size_bytes" in r:
            assert r["local_size_bytes"] == 0, f"{r['kernel']} spills to local memory"
