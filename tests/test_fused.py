"""Phase 2: fused distance + top-K kernel against the exact CPU reference (GPU only)."""
import numpy as np
import pytest

from bench import datasets, paths
from bench.ground_truth import exact_knn, recall_at_k
from conftest import requires_cupy

pytestmark = requires_cupy


def _data(n, dim, nq, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, dim)).astype(np.float32),
            rng.standard_normal((nq, dim)).astype(np.float32))


def _fused(xb, xq, k, **kw):
    import cupy as cp
    from engine import ops
    from engine.fused import fused_search

    X = cp.asarray(xb)
    Q = cp.asarray(xq)
    D, I = fused_search(Q, X, ops.row_norms(X), k, **kw)
    D = D + ops.row_norms(Q)[:, None]
    return cp.asnumpy(D), cp.asnumpy(I)


@pytest.mark.parametrize("variant", ["q1", "q8"])
@pytest.mark.parametrize("dim", [16, 33, 100, 128, 384])  # below, between and above the 32/64 chunks
@pytest.mark.parametrize("k", [1, 10, 64])
def test_fused_matches_exact(variant, dim, k):
    xb, xq = _data(5000, dim, 11, seed=dim + k)  # 11 queries: q8 has a partly empty block
    D, I = _fused(xb, xq, k, variant=variant)
    D_ref, I_ref = exact_knn(xb, xq, k)
    assert recall_at_k(I, I_ref, k) >= 0.999
    assert np.allclose(D, D_ref, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("variant", ["q1", "q8"])
@pytest.mark.parametrize("nseg", [1, 3, 64])
def test_fused_segments_do_not_change_results(variant, nseg):
    xb, xq = _data(20_011, 64, 9, seed=nseg)  # odd database size: ragged last segment and tile
    D1, _ = _fused(xb, xq, 10, variant=variant, nseg=1)
    D2, _ = _fused(xb, xq, 10, variant=variant, nseg=nseg)
    assert np.allclose(D1, D2, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("n", [1, 5, 31, 33])
def test_fused_tiny_database(n):
    """Fewer vectors than K or than one tile: missing results are padding (id -1)."""
    xb, xq = _data(n, 24, 3, seed=n)
    for variant in ("q1", "q8"):
        D, I = _fused(xb, xq, 10, variant=variant)
        D_ref, I_ref = exact_knn(xb, xq, min(n, 10))
        m = min(n, 10)
        assert np.allclose(D[:, :m], D_ref, rtol=1e-4, atol=1e-3)
        assert (I[:, m:] == -1).all()


@pytest.mark.parametrize("nq", [1, 3, 4, 7, 8, 9, 300])
def test_engine_batch_sizes(nq):
    """CudaFusedBruteForce picks q1 below FUSED_SMALL_BATCH (4) and q8 from there; both must be exact."""
    from baselines.common import to_numpy
    from engine.fused import CudaFusedBruteForce

    ds = datasets.synthetic(30_000, dim=128, nq=nq, n_clusters=64, seed=nq)
    s = CudaFusedBruteForce()
    s.build(ds.xb)
    D, I = s.search(ds.xq, 10)
    assert recall_at_k(to_numpy(I), ds.gt, 10) >= 0.999


def test_fused_queue_stays_in_registers():
    from engine import ops

    for r in ops.topk_resources():
        if r["kernel"].startswith("fused") and r["K"] <= 32 and "local_size_bytes" in r:
            assert r["local_size_bytes"] == 0, f"{r['kernel']} spills to local memory"


def test_sift1m_recall_fused():
    if not (paths.data_dir() / "sift1m" / "base.npy").is_file():
        pytest.skip("SIFT1M not cached yet")
    from baselines.common import to_numpy
    from engine.fused import CudaFusedBruteForce

    ds = datasets.load_sift1m()
    s = CudaFusedBruteForce()
    s.build(ds.xb)
    for nq in (1, 1000):  # q1 and q8 paths
        _, I = s.search(ds.xq[:nq], 10)
        r = recall_at_k(to_numpy(I), ds.gt[:nq], 10)
        print(f"SIFT1M fused recall@10 (nq={nq}) = {r:.4f}")
        assert r >= 0.999 or nq == 1 and r >= 0.9
