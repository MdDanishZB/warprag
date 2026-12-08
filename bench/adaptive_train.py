"""Train the learned search policy of Contribution C on the GPU engine's own features.

    python -m bench.adaptive_train --dataset sift1m            # nlist 1024, p1 2
    python -m bench.adaptive_train --dataset rag --nlist 256

For every training query and every candidate list (centroid rank p1..P-1) the label is how many of
the query's exact top-k neighbours that list holds. Features come from AdaptiveIVF.context, i.e.
exactly what the policy sees at search time. Training queries are dataset queries test_queries..end
(the benchmark uses the first test_queries).

Writes results/<ds>/adaptive_model.json (exported trees + metadata) and adaptive_train.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bench import datasets, paths  # noqa: E402
from bench.adaptive_common import export_hgb, neighbours_per_rank, ranks_of_true_neighbours  # noqa: E402


def training_data(eng, xq: np.ndarray, gt: np.ndarray, k: int = 10, batch: int = 1024):
    """X: (n_queries * (P - p1), F) float32 features, Y: matching neighbour counts."""
    import cupy as cp
    lov = eng.list_of_vector()
    Xs, Ys = [], []
    for s in range(0, len(xq), batch):
        ctx = eng.context(xq[s:s + batch], k)
        XP = cp.asnumpy(ctx.pair_X())
        probes = cp.asnumpy(ctx.probes)
        gt_lists = cp.asnumpy(lov[cp.asarray(gt[s:s + batch, :k], dtype=cp.int64)])
        ranks = ranks_of_true_neighbours(gt_lists, probes)
        Xs.append(XP.reshape(-1, XP.shape[2]))
        Ys.append(neighbours_per_rank(ranks, probes.shape[1])[:, eng.p1:].ravel())
    return np.concatenate(Xs), np.concatenate(Ys)


def fit_gain(X: np.ndarray, Y: np.ndarray, max_iter: int = 150, max_leaf_nodes: int = 15, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(loss="squared_error", max_iter=max_iter,
                                          max_leaf_nodes=max_leaf_nodes, learning_rate=0.1,
                                          random_state=seed)
    return model.fit(X, Y)


def model_json(model, eng, k: int, extra: dict | None = None) -> dict:
    from engine.adaptive import MODEL_FEATURES
    return {"version": 1, "kind": "gain", "features": MODEL_FEATURES, "p1": eng.p1, "p_max": eng.P,
            "k": k, "n_sub": eng.n_sub, "nlist": eng.base.nlist, "trees": export_hgb(model),
            **(extra or {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--p1", type=int, default=2)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--test-queries", type=int, default=4096, help="first N queries are kept for testing")
    a = ap.parse_args()

    from engine.adaptive import AdaptiveIVF
    from engine.ivf import CudaIVF

    t0 = time.time()
    ds = datasets.load(a.dataset)
    if len(ds.xq) <= a.test_queries:
        raise SystemExit(f"{ds.name} has only {len(ds.xq)} queries; need more than --test-queries")
    base = CudaIVF(nlist=a.nlist, mode="chunked")
    base.build(ds.xb)
    eng = AdaptiveIVF(base, p1=a.p1)
    print(f"index + list summaries ready ({time.time() - t0:.0f}s)")

    tr = slice(a.test_queries, None)
    X, Y = training_data(eng, ds.xq[tr], ds.gt[tr], a.k)
    n_val = len(X) // 5
    model = fit_gain(X[n_val:], Y[n_val:])
    mae = float(np.abs(np.clip(model.predict(X[:n_val]), 0, 10) - Y[:n_val]).mean())
    print(f"trained on {len(X) - n_val:,} (query, list) pairs; validation MAE {mae:.3f} neighbours/list "
          f"({time.time() - t0:.0f}s)")
    model = fit_gain(X, Y)  # final model on all training queries
    out = paths.results_dir(ds.name)
    info = {"dataset": ds.name, "train_queries": int(len(ds.xq) - a.test_queries), "val_mae": mae}
    (out / "adaptive_model.json").write_text(json.dumps(model_json(model, eng, a.k, info)))
    print(f"wrote {out / 'adaptive_model.json'}")


if __name__ == "__main__":
    main()
