"""Go/no-go simulation for Contribution C (query-adaptive IVF), CPU only (faiss-cpu + sklearn).

    python3 bench/adaptive_sim.py [--dataset sift1m] [--nlist 1024] [--p1 4]

Builds an IVF index like CudaIVF (k-means on a 200k sample, 20 iterations), then for every query
computes where its exact top-10 neighbours sit in its centroid order. That gives, exactly and without
timing anything, the recall and the vectors scanned by each policy:

    fixed      the same m lists for every query (today's IVF)
    ratio      no-ML rule: scan lists whose centroid is closer than tau * round-1 k-th distance
    learned    gradient-boosted trees predict the lists each query needs (x margin)
    oracle     each query scans exactly the lists it needs (upper bound, not deployable)

Train on queries 4096..end (never used by the benchmarks), test on 0..4095.
Writes results/<ds>/adaptive_sim.csv, adaptive_sim_hist.csv and fig_adaptive_sim.png.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # faiss + torch OpenMP on macOS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench import datasets, paths  # noqa: E402
from bench.adaptive_common import (FEATURES, P_MAX, best_allocation, export_gbr, features,  # noqa: E402
                                   gain_m, list_features, m_needed, neighbours_per_rank,
                                   pair_features, predict_m,
                                   ranks_of_true_neighbours, ratio_rule, recall_for_m, vectors_for_m)

K = 10
N_TEST = 4096
TARGETS = (0.90, 0.95, 0.98)


def build_ivf(xb, nlist, seed=1234, train_size=200_000, niter=20):
    import faiss
    d = xb.shape[1]
    rng = np.random.default_rng(seed)
    sample = xb[rng.choice(xb.shape[0], min(train_size, xb.shape[0]), replace=False)]
    km = faiss.Kmeans(d, nlist, niter=niter, seed=seed, verbose=False)
    km.train(sample)
    quant = faiss.IndexFlatL2(d)
    quant.add(km.centroids)
    _, assign = quant.search(xb, 1)
    return quant, assign[:, 0].astype(np.int64)


def list_summaries(xb, assign, centroids, nlist, n_sub=8, seed=0):
    """Per list: 90th-percentile member distance to the centroid, and n_sub sub-centroids."""
    import faiss
    d = xb.shape[1]
    order = np.argsort(assign, kind="stable")
    off = np.searchsorted(assign[order], np.arange(nlist + 1))
    radius = np.zeros(nlist, np.float32)
    subs = np.zeros((nlist, n_sub, d), np.float32)
    for l in range(nlist):
        pts = xb[order[off[l]:off[l + 1]]]
        if len(pts) == 0:
            subs[l] = centroids[l]
            continue
        radius[l] = np.quantile(np.sqrt(((pts - centroids[l]) ** 2).sum(1)), 0.9)
        if len(pts) <= n_sub:
            subs[l] = pts[np.arange(n_sub) % len(pts)]
        else:
            km = faiss.Kmeans(d, n_sub, niter=10, seed=seed + l, verbose=False)
            km.train(pts)
            subs[l] = km.centroids
    return radius, subs


def submin(xq, probe_ids, subs, batch=256):
    """(nq, P) squared distance from each query to the nearest sub-centroid of each probed list."""
    out = np.empty(probe_ids.shape, np.float32)
    for s in range(0, len(xq), batch):
        q = xq[s:s + batch]
        S = subs[probe_ids[s:s + batch]]                          # (b, P, n_sub, d)
        dist = ((S - q[:, None, None, :]) ** 2).sum(-1)
        out[s:s + batch] = dist.min(-1)
    return out


def round1(xb, xq, assign, probe_ids, p1):
    """Exact search inside each query's first p1 lists: best and k-th distance, vectors scanned."""
    order = np.argsort(assign, kind="stable")
    off = np.zeros(assign.max() + 2, dtype=np.int64)
    np.add.at(off, assign + 1, 1)
    off = np.cumsum(off)
    xs = xb[order]
    xs_norm = (xs.astype(np.float32) ** 2).sum(1)
    d1 = np.empty(len(xq), np.float32)
    dk = np.empty(len(xq), np.float32)
    nvec = np.empty(len(xq), np.int64)
    for i, q in enumerate(xq):
        rows = np.concatenate([np.arange(off[l], off[l + 1]) for l in probe_ids[i, :p1]])
        nvec[i] = len(rows)
        if len(rows) == 0:
            d1[i] = dk[i] = np.inf
            continue
        dist = xs_norm[rows] - 2 * xs[rows] @ q + q @ q
        part = np.partition(dist, min(K, len(dist)) - 1)[:K]
        d1[i], dk[i] = part.min(), (part.max() if len(dist) >= K else np.inf)
    return d1, dk, nvec


def curve(name, params, ms, ranks, cum):
    rows = []
    for p, m in zip(params, ms):
        r = recall_for_m(ranks, m)
        rows.append({"policy": name, "param": p, "recall10": r.mean(), "recall10_p10": np.quantile(r, 0.1),
                     "avg_lists": np.mean(m), "avg_vectors": vectors_for_m(cum, m).mean()})
    return rows


def cost_at(df, policy, target):
    """Smallest average vectors scanned at which a policy reaches the target mean recall."""
    d = df[(df.policy == policy) & (df.recall10 >= target)]
    return d.avg_vectors.min() if len(d) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--p1", default="1,2,4,8", help="round-1 lists; a list is swept")
    a = ap.parse_args()

    t0 = time.time()
    ds = datasets.load(a.dataset)
    xb, xq, gt = ds.xb, ds.xq, ds.gt[:, :K]
    print(f"{ds.name}: base {xb.shape}, queries {xq.shape}")
    quant, assign = build_ivf(xb, a.nlist)
    centroids = quant.reconstruct_n(0, a.nlist)
    sizes = np.bincount(assign, minlength=a.nlist)
    print(f"IVF built ({time.time() - t0:.0f}s): list size mean {sizes.mean():.0f}, max/mean "
          f"{sizes.max() / sizes.mean():.1f}")

    dc, probe_ids = quant.search(xq, P_MAX)                 # sorted squared centroid distances
    ranks = ranks_of_true_neighbours(assign[gt], probe_ids)
    cum = np.concatenate([np.zeros((len(xq), 1)), np.cumsum(sizes[probe_ids], axis=1)], axis=1)
    qnorm = (xq.astype(np.float32) ** 2).sum(1)
    radius, subs = list_summaries(xb, assign, centroids, a.nlist)
    radius_r, submin_r = radius[probe_ids], submin(xq, probe_ids, subs)
    print(f"list summaries ready ({time.time() - t0:.0f}s)")
    m_full = m_needed(ranks, 1.0)
    print(f"lists needed for full recall@10: median {np.median(m_full):.0f}, "
          f"p90 {np.quantile(m_full, 0.9):.0f}, beyond {P_MAX}: {(ranks.max(1) >= P_MAX).mean():.1%}")

    n_test = min(N_TEST, len(xq) // 2)
    te, tr = np.arange(n_test), np.arange(n_test, len(xq))
    R, C = ranks[te], cum[te]
    fixed_m = list(range(1, P_MAX + 1))
    taus = np.round(np.geomspace(0.6, 4.0, 40), 3)
    margins = np.round(np.geomspace(0.5, 12.0, 40), 3)
    oracle_r = np.linspace(0.5, 1.0, 11)
    lams = np.geomspace(1e-5, 1e-1, 60)
    from sklearn.ensemble import GradientBoostingRegressor
    rows = curve("fixed", fixed_m, fixed_m, R, C)
    importances = {}
    for p1 in [int(v) for v in str(a.p1).split(",")]:
        d1, dk, nvec = round1(xb, xq, assign, probe_ids, p1)
        X = features(np, dc, d1, dk, nvec, qnorm, p1)
        model = GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.1, subsample=0.8,
                                          random_state=0)
        model.fit(X[tr], np.log2(m_full[tr]))
        trees = export_gbr(model)
        err = np.abs(np.log2(m_full[te]) - model.predict(X[te]))
        print(f"p1={p1}: model test |log2 error| median {np.median(err):.2f} (1.0 = off by 2x) "
              f"[{time.time() - t0:.0f}s]")
        importances[p1] = model.feature_importances_
        # gain model: predicted neighbours in each candidate list, scan while neighbours/vector >= lambda
        sizes_r = sizes[probe_ids]
        XP = pair_features(np, X, dc, dk, sizes_r, p1)
        Y = neighbours_per_rank(ranks)[:, p1:]
        from sklearn.ensemble import HistGradientBoostingRegressor
        gmodel = HistGradientBoostingRegressor(loss="squared_error", max_iter=150, max_leaf_nodes=15,
                                               learning_rate=0.1, random_state=0)
        gmodel.fit(XP[tr].reshape(-1, XP.shape[2]), Y[tr].ravel())
        G = np.clip(gmodel.predict(XP[te].reshape(-1, XP.shape[2])).reshape(len(te), -1), 0, 10)
        # same model with the richer per-list features
        XL = np.concatenate([XP, list_features(np, dc, dk, radius_r, submin_r, p1)], axis=2)
        gmodel2 = HistGradientBoostingRegressor(loss="squared_error", max_iter=150, max_leaf_nodes=15,
                                                learning_rate=0.1, random_state=0)
        gmodel2.fit(XL[tr].reshape(-1, XL.shape[2]), Y[tr].ravel())
        G2 = np.clip(gmodel2.predict(XL[te].reshape(-1, XL.shape[2])).reshape(len(te), -1), 0, 10)
        print(f"p1={p1}: gain+list model test MAE {np.abs(G2 - Y[te]).mean():.3f}")
        print(f"p1={p1}: gain model test MAE {np.abs(G - Y[te]).mean():.3f} neighbours/list "
              f"[{time.time() - t0:.0f}s]")
        for name, ms, params in (
                ("gain", [gain_m(G, sizes_r[te], lam, p1) for lam in lams], lams),
                ("gain+list", [gain_m(G2, sizes_r[te], lam, p1) for lam in lams], lams),
                ("gain-oracle", [gain_m(Y[te], sizes_r[te], lam, p1) for lam in lams], lams),
                ("ratio", [ratio_rule(dc[te], dk[te], t, p1) for t in taus], taus),
                ("learned", [predict_m(trees, X[te], s, p1) for s in margins], margins),
                ("oracle", [np.maximum(m_needed(R, r), p1) for r in oracle_r], oracle_r)):
            for row in curve(name, params, ms, R, C):
                rows.append({**row, "p1": p1})
    best_t = np.round(np.arange(0.80, 0.991, 0.01), 2)
    rows += [{"policy": "best", "param": t, "recall10": t, "avg_vectors": best_allocation(R, C, t)}
             for t in best_t]
    df = pd.DataFrame(rows)
    out = paths.results_dir(ds.name)
    df.to_csv(out / "adaptive_sim.csv", index=False)
    pd.DataFrame({"m_full": m_full[te]}).value_counts().sort_index().rename("queries").to_csv(
        out / "adaptive_sim_hist.csv")
    pd.DataFrame({"feature": FEATURES, **{f"p1_{p}": v for p, v in importances.items()}}).to_csv(
        out / "adaptive_sim_features.csv", index=False)

    best = None
    cols = ("fixed", "ratio", "learned", "gain", "gain+list", "gain-oracle", "best")
    for p1 in sorted(df.p1.dropna().unique()):
        sub = df[df.policy.isin(["fixed", "best"]) | (df.p1 == p1)]
        print(f"\np1={int(p1)}: vectors scanned per query to reach a mean recall@10 (test queries)")
        print(f"{'target':>7}" + "".join(f"{c:>12}" for c in cols) + "   gain saves  vs ratio")
        for t in TARGETS:
            c = {p: cost_at(sub, p, t) for p in cols}
            g = min(c["gain"], c["gain+list"])
            save, vs_ratio = 1 - g / c["fixed"], 1 - g / c["ratio"]
            print(f"{t:>7.2f}" + "".join(f"{c[p]:>12.0f}" for p in cols) + f"   {save:>10.0%} {vs_ratio:>9.0%}")
            if t == 0.95 and save == save and (best is None or save > best[1]):
                best = (int(p1), save, vs_ratio)
    if best is None:
        print("\nGO/NO-GO: no policy reached recall 0.95 -> NO-GO")
    else:
        go = best[1] >= 0.25 and best[2] > 0.05
        print(f"\nGO/NO-GO at recall 0.95 (best p1={best[0]}): the gain model saves {best[1]:.0%} of the "
              f"vectors vs fixed nprobe and {best[2]:.0%} vs the ratio rule -> {'GO' if go else 'NO-GO'} "
              f"(needs >= 25% and > 5%)")
    plot(df[df.policy.isin(["fixed", "best"]) | (df.p1 == (best[0] if best else 4))], m_full[te], out)
    print(f"wrote {out}/adaptive_sim.csv, fig_adaptive_sim.png ({time.time() - t0:.0f}s total)")


def plot(df, m_full, out):
    import matplotlib
    matplotlib.use("Agg")
    from bench.plot_style import INK_MUTED, SLOTS, finish, new_figure
    fig, ax = new_figure(7.0, 4.5)
    style = {"fixed": (SLOTS[3], "-", "fixed nprobe (today)"), "ratio": (INK_MUTED, "--", "ratio rule (no ML)"),
             "learned": (SLOTS[6], "-", "learned: lists for full recall"),
             "gain": (SLOTS[5], "-", "learned: neighbours per list"),
             "gain+list": (SLOTS[0], "-", "learned: neighbours per list + list features (ours)"),
             "best": (SLOTS[2], ":", "best possible allocation (oracle)")}
    for p, (c, ls, label) in style.items():
        d = df[df.policy == p].dropna(subset=["avg_vectors"]).sort_values("avg_vectors")
        ax.plot(d.avg_vectors, d.recall10, ls, color=c, lw=2, label=label)
    ax.set_xscale("log")
    ax.set_ylim(0.6, 1.005)
    finish(fig, ax, "Simulated query-adaptive IVF (test queries)", "vectors scanned per query (mean)",
           "recall@10")
    fig.savefig(out / "fig_adaptive_sim.png", dpi=150)

    fig, ax = new_figure(7.0, 3.5)
    vals, counts = np.unique(m_full, return_counts=True)
    ax.bar(vals, counts / counts.sum(), color=SLOTS[0], width=0.8)
    ax.set_xscale("log", base=2)
    finish(fig, ax, "Lists each query needs for full recall@10", "lists in centroid order (64 = 64 or more)",
           "share of queries", legend=False)
    fig.savefig(out / "fig_adaptive_sim_hist.png", dpi=150)


if __name__ == "__main__":
    main()
