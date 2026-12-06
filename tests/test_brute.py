"""Phase 1: CUDA two-step brute force against the exact CPU reference (GPU only)."""
import numpy as np
import pytest

from bench import datasets, paths
from bench.ground_truth import exact_knn, recall_at_k
from conftest import requires_cupy

pytestmark = requires_cupy


@pytest.fixture(scope="module")
def small():
    return datasets.synthetic(30_000, dim=100, nq=200, n_clusters=64, seed=5)  # dim not a multiple of 16


def test_row_norms():
    import cupy as cp
    from engine import ops

    x = np.random.default_rng(0).standard_normal((1000, 77)).astype(np.float32)
    got = cp.asnumpy(ops.row_norms(cp.asarray(x)))
    assert np.allclose(got, (x.astype(np.float64) ** 2).sum(1), rtol=1e-5)


@pytest.mark.parametrize("distance", ["tiled", "cublas"])
def test_distance_kernel(distance):
    import cupy as cp
    from engine import ops

    rng = np.random.default_rng(1)
    Q = rng.standard_normal((37, 45)).astype(np.float32)   # odd shapes exercise the bounds checks
    X = rng.standard_normal((1001, 45)).astype(np.float32)
    D = cp.empty((37, 1001), dtype=cp.float32)
    Xg = cp.asarray(X)
    fn = ops.l2_distance_tiled if distance == "tiled" else ops.l2_distance_cublas
    fn(cp.asarray(Q), Xg, ops.row_norms(Xg), D)
    ref = (X.astype(np.float64) ** 2).sum(1)[None, :] - 2 * Q.astype(np.float64) @ X.T.astype(np.float64)
    assert np.allclose(cp.asnumpy(D), ref, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("distance", ["tiled", "cublas"])
@pytest.mark.parametrize("k", [1, 10, 50])
def test_bruteforce_exact(small, distance, k):
    from baselines.common import to_numpy
    from engine.brute import CudaBruteForce

    s = CudaBruteForce(distance=distance)
    s.build(small.xb)
    D, I = s.search(small.xq, k)
    D_ref, I_ref = exact_knn(small.xb, small.xq, k)
    assert recall_at_k(to_numpy(I), I_ref, k) >= 0.999
    assert np.allclose(to_numpy(D), D_ref, rtol=1e-3, atol=1e-1)


@pytest.mark.parametrize("batch", [1, 3, 200])
def test_bruteforce_chunked_matches_unchunked(small, batch):
    """A tiny memory budget forces many database chunks + splits; results must not change."""
    from baselines.common import to_numpy
    from engine.brute import CudaBruteForce

    big, tiny = CudaBruteForce(), CudaBruteForce(mem_budget_gb=1e-4)
    big.build(small.xb)
    tiny.build(small.xb)
    D1, _ = big.search(small.xq[:batch], 10)
    D2, _ = tiny.search(small.xq[:batch], 10)
    assert np.allclose(to_numpy(D1), to_numpy(D2), rtol=1e-5, atol=1e-3)


def test_sift1m_recall():
    """Full SIFT1M, 1,000 queries. Skipped until the dataset is cached (bench.datasets sift1m)."""
    if not (paths.data_dir() / "sift1m" / "base.npy").is_file():
        pytest.skip("SIFT1M not cached yet")
    from baselines.common import to_numpy
    from engine.brute import CudaBruteForce

    ds = datasets.load_sift1m()
    s = CudaBruteForce()
    s.build(ds.xb)
    _, I = s.search(ds.xq[:1000], 10)
    r = recall_at_k(to_numpy(I), ds.gt[:1000], 10)
    print(f"SIFT1M recall@10 = {r:.4f}")
    assert r >= 0.999
