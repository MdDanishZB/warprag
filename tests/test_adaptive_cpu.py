"""Contribution C helpers that need no GPU: labels, recall/cost bookkeeping, policies, tree export.

Runs with pytest, or as a plain script:  python3 tests/test_adaptive_cpu.py   (needs scikit-learn)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.adaptive_common import (FEATURES, LIST_FEATURES, PAIR_FEATURES, best_allocation,  # noqa: E402
                                   export_gbr, export_hgb, features, gain_m, list_features, m_needed,
                                   neighbours_per_rank, pair_features, ranks_of_true_neighbours,
                                   ratio_rule, recall_for_m, tree_eval, vectors_for_m)

HAVE_SK = importlib.util.find_spec("sklearn") is not None
try:
    import pytest
    needs_sklearn = pytest.mark.skipif(not HAVE_SK, reason="needs scikit-learn")
except ImportError:
    def needs_sklearn(f):
        return f


def _toy():
    # 2 queries, k = 3, P = 5 lists in centroid order; neighbour list ranks per query
    probe_ids = np.array([[7, 3, 9, 1, 0], [2, 4, 6, 8, 5]])
    gt_lists = np.array([[7, 7, 9], [2, 8, 11]])           # query 1: list 11 is not probed
    sizes = np.array([[10, 20, 30, 40, 50], [5, 5, 5, 5, 5]])
    cum = np.concatenate([np.zeros((2, 1)), np.cumsum(sizes, axis=1)], axis=1)
    return probe_ids, gt_lists, sizes, cum


def test_ranks_and_labels():
    probe_ids, gt_lists, _, _ = _toy()
    r = ranks_of_true_neighbours(gt_lists, probe_ids)
    assert r.tolist() == [[0, 0, 2], [0, 3, 5]]
    assert m_needed(r, 1.0).tolist() == [3, 6]             # 6 = beyond P (clipped later by p_max)
    assert m_needed(r, 2 / 3).tolist() == [1, 4]
    assert neighbours_per_rank(r, 5).tolist() == [[2, 0, 1, 0, 0], [1, 0, 0, 1, 0]]


def test_recall_and_cost():
    probe_ids, gt_lists, sizes, cum = _toy()
    r = ranks_of_true_neighbours(gt_lists, probe_ids)
    assert np.allclose(recall_for_m(r, 1), [2 / 3, 1 / 3])
    assert np.allclose(recall_for_m(r, np.array([3, 5])), [1.0, 2 / 3])
    assert vectors_for_m(cum, np.array([1, 5])).tolist() == [10, 25]


def test_gain_rule_takes_cheap_neighbours_first():
    # one query; lists after p1=1 hold [1, 0, 1] neighbours at sizes [10, 10, 1000]
    gain = np.array([[1.0, 0.0, 1.0]])
    sizes = np.array([[5, 10, 10, 1000]])
    assert gain_m(gain, sizes, lam=0.05, p1=1).tolist() == [2]   # 1 neighbour for 10 vectors: worth it
    assert gain_m(gain, sizes, lam=0.2, p1=1).tolist() == [1]    # nothing is worth 0.2 per vector
    assert gain_m(gain, sizes, lam=1e-4, p1=1).tolist() == [4]   # everything is


def test_best_allocation_never_worse_than_fixed():
    rng = np.random.default_rng(0)
    ranks = rng.integers(0, 20, size=(200, 10))
    sizes = rng.integers(50, 500, size=(200, 64))
    cum = np.concatenate([np.zeros((200, 1)), np.cumsum(sizes, axis=1)], axis=1)
    for m in (4, 8, 16):
        t = recall_for_m(ranks, m).mean()
        assert best_allocation(ranks, cum, t) <= vectors_for_m(cum, m).mean() + 1e-6


def test_ratio_rule_bounds():
    dc = np.sort(np.random.default_rng(1).random((5, 64)), axis=1)
    m = ratio_rule(dc, dk=np.full(5, 0.5), tau=1.0, p1=2)
    assert (m >= 2).all() and (m <= 64).all()


def test_feature_shapes_and_names():
    rng = np.random.default_rng(2)
    nq, P, p1 = 7, 64, 2
    dc = np.sort(rng.random((nq, P)).astype(np.float32) + 0.1, axis=1)
    dk = rng.random(nq).astype(np.float32) + 0.5
    dk[0] = np.inf                                           # fewer than k results in round 1
    Xq = features(np, dc, dk * 0.5, dk, rng.integers(1, 100, nq), rng.random(nq) + 1, p1)
    assert Xq.shape == (nq, len(FEATURES)) and np.isfinite(Xq).all()
    sizes = rng.integers(1, 100, (nq, P))
    XP = pair_features(np, Xq, dc, dk, sizes, p1)
    XL = list_features(np, dc, dk, rng.random((nq, P)), rng.random((nq, P)), p1)
    assert XP.shape == (nq, P - p1, len(PAIR_FEATURES)) and XL.shape == (nq, P - p1, len(LIST_FEATURES))
    assert np.isfinite(XP).all() and np.isfinite(XL).all()


@needs_sklearn
def test_tree_export_matches_sklearn():
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 6)).astype(np.float32)
    y = 2 * X[:, 0] + np.sin(3 * X[:, 1]) + (X[:, 2] > 0.5)
    for model, export in ((HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=9, random_state=0),
                           export_hgb),
                          (GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=0),
                           export_gbr)):
        model.fit(X[:2000], y[:2000])
        ours = tree_eval(export(model), X[2000:])
        ref = model.predict(X[2000:])
        close = np.isclose(ours, ref, rtol=1e-4, atol=1e-4)
        assert close.mean() > 0.995, f"{type(model).__name__}: {1 - close.mean():.2%} differ"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        if name == "test_tree_export_matches_sklearn" and not HAVE_SK:
            print(f"SKIP {name}: needs scikit-learn")
            continue
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
