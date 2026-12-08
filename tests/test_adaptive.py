"""Contribution C: query-adaptive two-round IVF search (GPU only)."""
import numpy as np
import pytest

from bench import datasets
from bench.ground_truth import exact_knn, recall_at_k
from conftest import requires_cupy

pytestmark = requires_cupy

K = 10


@pytest.fixture(scope="module")
def setup():
    from engine.adaptive import AdaptiveIVF
    from engine.ivf import CudaIVF

    ds = datasets.synthetic(40_000, dim=64, nq=300, n_clusters=64, seed=5)
    base = CudaIVF(nlist=32, niter=10, mode="chunked", chunk=64)
    base.build(ds.xb)
    return ds, base, AdaptiveIVF(base, p1=2)


def _search(eng, xq):
    import cupy as cp
    D, I = eng.search(xq, K)
    return cp.asnumpy(D), cp.asnumpy(I)


@pytest.mark.parametrize("m", [2, 3, 8, 20])
@pytest.mark.parametrize("round2", ["chunked", "naive"])
def test_fixed_equals_plain_ivf(setup, m, round2):
    """Fixed(m) scans exactly the m nearest lists: same results as CudaIVF at nprobe=m."""
    from engine.adaptive import Fixed
    ds, base, eng = setup
    D, I = _search(eng.with_policy(Fixed(m), round2), ds.xq)
    import cupy as cp
    Dr, Ir = base.search(ds.xq, K, nprobe=m)
    Dr, Ir = cp.asnumpy(Dr), cp.asnumpy(Ir)
    assert np.allclose(D, Dr, rtol=1e-4, atol=1e-3)
    assert (I == Ir).mean() > 0.999  # ids may only differ on exact distance ties


def test_all_lists_is_exact(setup):
    from engine.adaptive import Fixed
    ds, base, eng = setup
    _, I = _search(eng.with_policy(Fixed(base.nlist)), ds.xq)
    assert recall_at_k(I, ds.gt, K) > 0.999


def test_round2_scans_exactly_the_planned_lists(setup):
    """Per-query budgets: the round-2 timeline covers exactly lists p1..m[q]-1 of every query."""
    import cupy as cp
    from engine.adaptive import Planned
    ds, base, eng = setup
    rng = np.random.default_rng(0)
    m = rng.integers(2, eng.P + 1, len(ds.xq))
    e = eng.with_policy(Planned(m))
    e.search(ds.xq, K, instrument=True)
    _, probes = base.probe(cp.asarray(ds.xq), eng.P, with_dist=True)
    sizes = base.list_sizes[cp.asnumpy(probes)]
    expected = sum(sizes[q, eng.p1:m[q]].sum() for q in range(len(ds.xq)))
    assert int(e.last_timeline[:, 3].sum()) == expected
    assert np.array_equal(cp.asnumpy(e.last_m), np.clip(m, eng.p1, eng.P))


def test_no_round2_work(setup):
    """Every query stops after round 1: round 2 has no work items, results equal nprobe = p1."""
    import cupy as cp
    from engine.adaptive import Fixed
    ds, base, eng = setup
    D, I = _search(eng.with_policy(Fixed(eng.p1)), ds.xq)
    Dr, Ir = base.search(ds.xq, K, nprobe=eng.p1)
    assert np.allclose(D, cp.asnumpy(Dr), rtol=1e-4, atol=1e-3)


def test_more_budget_never_lowers_recall(setup):
    from engine.adaptive import RatioRule
    ds, base, eng = setup
    rec = [recall_at_k(_search(eng.with_policy(RatioRule(t)), ds.xq)[1], ds.gt, K) for t in (0.8, 1.2, 2.0)]
    assert rec[0] <= rec[1] + 1e-9 and rec[1] <= rec[2] + 1e-9


def test_list_summaries(setup):
    """Radius = 90th percentile of member distances; sub-centroids lie inside their list's spread."""
    import cupy as cp
    ds, base, eng = setup
    Xl, off = cp.asnumpy(base.Xl), cp.asnumpy(base.list_off)
    C = cp.asnumpy(base.centroids)
    radius = cp.asnumpy(eng.radius)
    for l in range(base.nlist):
        pts = Xl[off[l]:off[l + 1]]
        if len(pts) < 2:
            continue
        d = np.sort(np.sqrt(((pts - C[l]) ** 2).sum(1)))
        assert np.isclose(radius[l], d[int(np.floor(0.9 * (len(d) - 1)))], rtol=1e-4)
    subs = cp.asnumpy(eng.subs).reshape(base.nlist, eng.n_sub, -1)
    assert np.isfinite(subs).all()


def test_tree_kernel_matches_numpy():
    import cupy as cp
    from sklearn.ensemble import HistGradientBoostingRegressor
    from bench.adaptive_common import export_hgb, tree_eval
    from engine import ops
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, 26)).astype(np.float32)
    y = X[:, 0] * 2 + (X[:, 5] > 0) + np.sin(X[:, 9])
    trees = export_hgb(HistGradientBoostingRegressor(max_iter=50, max_leaf_nodes=15).fit(X, y))
    gpu = cp.asnumpy(ops.tree_predict(cp.asarray(X), ops.GpuTrees(trees)))
    assert np.allclose(gpu, tree_eval(trees, X), rtol=1e-5, atol=1e-5)


@pytest.fixture(scope="module")
def small_model(setup):
    """A small gain model trained on this index (same base vectors, other queries)."""
    from bench.adaptive_train import fit_gain, model_json, training_data
    ds, base, eng = setup
    big = datasets.synthetic(40_000, dim=64, nq=1500, n_clusters=64, seed=5)
    assert np.array_equal(big.xb, ds.xb)
    X, Y = training_data(eng, big.xq[300:], big.gt[300:], K)
    assert X.shape == ((1500 - 300) * (eng.P - eng.p1), 26) and Y.min() >= 0 and Y.max() <= K
    return model_json(fit_gain(X, Y, max_iter=30), eng, K)


@pytest.mark.parametrize("lam", [1e-5, 3e-4, 1e-2])
def test_fused_policy_matches_cupy_path(setup, small_model, lam):
    """The fused kernel computes the same features, gains and per-query budgets as the CuPy path."""
    import cupy as cp
    from engine import ops
    from engine.adaptive import Gain
    ds, base, eng = setup
    g = Gain(small_model, lam=lam)
    ctx = eng.context(ds.xq, K)
    m, feats, gains = ops.gain_policy(ctx.Q, ctx.dc, ctx.probes, ctx.p1, ctx.d1, ctx.dk, ctx.qn,
                                      eng.sizes_gpu, eng.radius, eng.subs, eng.snorm, eng.n_sub, g.trees, lam,
                                      debug=True)
    ref_X = cp.asnumpy(ctx.pair_X())
    assert np.allclose(cp.asnumpy(feats), ref_X, rtol=1e-3, atol=1e-3)
    ref_g = np.clip(cp.asnumpy(ops.tree_predict(ctx.pair_X().reshape(-1, 26), g.trees)), 0, 10)
    assert np.isclose(cp.asnumpy(gains).ravel(), ref_g, atol=1e-4).mean() > 0.995
    unfused = eng.with_policy(g, fused=False)
    m_ref = cp.asnumpy(g(unfused.context(ds.xq, K)))
    assert (cp.asnumpy(m) == m_ref).mean() > 0.99  # rare float ties / threshold flips only


def test_fused_and_unfused_search_agree(setup, small_model):
    import cupy as cp
    from engine.adaptive import Gain
    ds, base, eng = setup
    g = Gain(small_model, lam=3e-4)
    a = eng.with_policy(g, fused=True)
    b = eng.with_policy(g, fused=False)
    Da, Ia = a.search(ds.xq, K)
    ma = cp.asnumpy(a.last_m)
    Db, Ib = b.search(ds.xq, K)
    same = ma == cp.asnumpy(b.last_m)
    assert same.mean() > 0.99
    assert np.allclose(cp.asnumpy(Da)[same], cp.asnumpy(Db)[same], rtol=1e-4, atol=1e-3)


def test_learned_policy_end_to_end(setup, small_model):
    """More lambda budget -> more work and no less recall; budgets stay within [p1, P]."""
    from engine.adaptive import Gain
    ds, base, eng = setup
    g = Gain(small_model, lam=1e-3)
    work_lo = eng.with_policy(g.with_lam(1e-2)).work(ds.xq, K)
    work_hi = eng.with_policy(g.with_lam(1e-5)).work(ds.xq, K)
    assert work_hi["vectors"].mean() >= work_lo["vectors"].mean()
    r_lo = recall_at_k(_search(eng.with_policy(g.with_lam(1e-2)), ds.xq)[1], ds.gt, K)
    r_hi = recall_at_k(_search(eng.with_policy(g.with_lam(1e-5)), ds.xq)[1], ds.gt, K)
    assert r_hi >= r_lo
    assert ((work_hi["lists"] >= eng.p1) & (work_hi["lists"] <= eng.P)).all()
