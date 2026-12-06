"""Phase 3: prefix sum, k-means, IVF build layout and IVF search (GPU only)."""
import numpy as np
import pytest

from bench import datasets, paths
from bench.ground_truth import exact_knn, recall_at_k
from conftest import requires_cupy

pytestmark = requires_cupy


@pytest.mark.parametrize("n", [0, 1, 5, 1023, 1024, 1025, 4096, 100_003])
def test_exclusive_scan(n):
    import cupy as cp
    from engine import ops

    x = np.random.default_rng(n).integers(0, 50, n).astype(np.int32)
    out = cp.asnumpy(ops.exclusive_scan(cp.asarray(x)))
    assert np.array_equal(out, np.concatenate([[0], np.cumsum(x)]).astype(np.int32))


def test_kmeans_update_matches_numpy():
    import cupy as cp
    from engine import ops

    rng = np.random.default_rng(0)
    X = rng.standard_normal((5000, 37)).astype(np.float32)
    assign = rng.integers(0, 20, 5000).astype(np.int32)
    assign[assign == 7] = 8  # leave cluster 7 empty: its centroid must stay unchanged
    C0 = rng.standard_normal((20, 37)).astype(np.float32)
    C = cp.asarray(C0)
    counts = cp.asnumpy(ops.kmeans_update(cp.asarray(X), cp.asarray(assign), C))
    assert np.array_equal(counts, np.bincount(assign, minlength=20))
    C = cp.asnumpy(C)
    for c in range(20):
        exp = X[assign == c].mean(0) if counts[c] else C0[c]
        assert np.allclose(C[c], exp, rtol=1e-4, atol=1e-5), c


def test_kmeans_converges():
    from engine.kmeans import train_kmeans

    ds = datasets.synthetic(20_000, dim=32, nq=1, n_clusters=50, seed=1, with_gt=False)
    C, st = train_kmeans(ds.xb, nlist=64, niter=15, seed=0)
    obj = np.array(st["objective"])
    assert obj[-1] < obj[0]
    # Lloyd never increases the objective; allow float noise and the tiny nudge of re-seeding
    assert (np.diff(obj) <= 1e-3 * obj[:-1]).all(), "objective went up"
    assert C.shape == (64, 32)


def test_ivf_build_layout():
    import cupy as cp
    from engine.ivf import CudaIVF

    ds = datasets.synthetic(30_000, dim=48, nq=1, n_clusters=40, seed=2, with_gt=False)
    ivf = CudaIVF(nlist=50, niter=10)
    ivf.build(ds.xb)
    off = cp.asnumpy(ivf.list_off)
    ids = cp.asnumpy(ivf.ids)
    Xl = cp.asnumpy(ivf.Xl)
    assert off[0] == 0 and off[-1] == 30_000 and np.array_equal(np.diff(off), ivf.list_sizes)
    assert np.array_equal(np.sort(ids), np.arange(30_000))         # every vector exactly once
    assert np.array_equal(Xl, ds.xb[ids])                           # copied to the right slot
    assert np.allclose(cp.asnumpy(ivf.norm_l), (Xl.astype(np.float64) ** 2).sum(1), rtol=1e-5)
    # every vector sits in the list of (one of) its nearest centroids
    C = cp.asnumpy(ivf.centroids).astype(np.float64)
    X64 = Xl.astype(np.float64)
    d = (X64 ** 2).sum(1)[:, None] - 2 * X64 @ C.T + (C ** 2).sum(1)[None, :]
    own = np.repeat(np.arange(50), ivf.list_sizes)
    assert (d[np.arange(30_000), own] <= d.min(1) * (1 + 1e-4) + 1e-3).all()


@pytest.fixture(scope="module")
def small_ivf():
    from engine.ivf import CudaIVF

    ds = datasets.synthetic(40_000, dim=64, nq=200, n_clusters=64, seed=3)
    ivf = CudaIVF(nlist=32, niter=10)
    ivf.build(ds.xb)
    return ds, ivf


def test_full_probe_is_exact(small_ivf):
    """Probing every list must give the exact answer."""
    from baselines.common import to_numpy

    ds, ivf = small_ivf
    D, I = ivf.search(ds.xq, 10, nprobe=32)
    assert recall_at_k(to_numpy(I), ds.gt, 10) >= 0.999
    D_ref, _ = exact_knn(ds.xb, ds.xq, 10)
    assert np.allclose(to_numpy(D), D_ref, rtol=1e-3, atol=1e-2)


def test_recall_grows_with_nprobe(small_ivf):
    from baselines.common import to_numpy

    ds, ivf = small_ivf
    recalls = [recall_at_k(to_numpy(ivf.search(ds.xq, 10, nprobe=p)[1]), ds.gt, 10) for p in (1, 4, 16, 32)]
    assert all(b >= a - 1e-9 for a, b in zip(recalls, recalls[1:])), recalls
    assert recalls[0] < recalls[-1]


@pytest.mark.parametrize("batch", [1, 3, 200])
def test_batch_sizes_and_k(small_ivf, batch):
    from baselines.common import to_numpy

    ds, ivf = small_ivf
    for k in (1, 10, 50):
        D, I = ivf.search(ds.xq[:batch], k, nprobe=32)
        D_ref, I_ref = exact_knn(ds.xb, ds.xq[:batch], k)
        assert recall_at_k(to_numpy(I), I_ref, k) >= 0.99
        assert to_numpy(D).shape == (batch, k)


def test_profile_breakdown(small_ivf):
    ds, ivf = small_ivf
    ivf.search(ds.xq, 10, nprobe=8, profile=True)
    assert {"coarse_ms", "scan_ms", "merge_ms", "blocks"} <= set(ivf.last_profile)
    assert all(v >= 0 for v in ivf.last_profile.values())


def test_scan_queue_stays_in_registers():
    from engine import ops

    for r in ops.topk_resources():
        if r["kernel"].startswith("ivf_scan") and r["K"] <= 32 and "local_size_bytes" in r:
            assert r["local_size_bytes"] == 0, f"{r['kernel']} spills to local memory"


def test_sift1m_ivf_recall():
    """nlist=1024 on SIFT1M: recall@10 >= 0.95 at some nprobe <= 64 (build plan target)."""
    if not (paths.data_dir() / "sift1m" / "base.npy").is_file():
        pytest.skip("SIFT1M not cached yet")
    from baselines.common import to_numpy
    from engine.ivf import CudaIVF

    ds = datasets.load_sift1m()
    ivf = CudaIVF(nlist=1024)
    ivf.build(ds.xb)
    r = {p: recall_at_k(to_numpy(ivf.search(ds.xq[:1000], 10, nprobe=p)[1]), ds.gt[:1000], 10)
         for p in (16, 32, 64)}
    print("SIFT1M IVF recall@10:", r, "| list sizes:", ivf.list_size_stats())
    assert max(r.values()) >= 0.95
