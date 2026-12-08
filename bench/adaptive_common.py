"""Shared pieces of the query-adaptive IVF (Contribution C), usable on CPU (NumPy) and GPU (CuPy).

Two-round search: every query scans its p1 nearest lists, then a policy decides how many lists m
(in that query's centroid order) it needs in total; round 2 scans lists p1..m-1.

    FEATURES / features(xp, ...)   per-query features available after round 1 (same code on CPU and GPU)
    ranks_of_true_neighbours        rank of the list holding each exact top-k neighbour (labels)
    m_needed / recall_for_m         labels and the recall a per-query budget m achieves
    export_gbr / tree_eval          gradient-boosted trees -> flat arrays -> evaluation (NumPy reference
                                    for the CUDA kernel)

All distances are true squared L2.
"""
from __future__ import annotations

import numpy as np

P_MAX = 64  # coarse top-K cap (largest compiled K)

FEATURES = [*(f"dc{j}_over_dc0" for j in range(1, 9)),
            "log_dc0", "log_d1", "log_dk", "dk_over_next_centroid", "gap_1_k",
            "centroids_closer_than_dk", "log_round1_vectors", "log_qnorm"]


def features(xp, dc, d1, dk, round1_vectors, qnorm, p1: int):
    """dc: (nq, P) sorted centroid distances; d1/dk: best and k-th distance after round 1 (nq,);
    round1_vectors: vectors scanned in round 1 (nq,); qnorm: ||q||^2 (nq,). Returns (nq, 16) float32."""
    eps = xp.float32(1e-6)
    dc = dc.astype(xp.float32)
    d0 = xp.maximum(dc[:, 0], eps)
    dk = xp.where(xp.isfinite(dk), dk, dc[:, -1] * 4)  # fewer than k results in round 1
    d1 = xp.where(xp.isfinite(d1), d1, dk)
    cols = [dc[:, j] / d0 for j in range(1, 9)]
    cols += [xp.log(d0), xp.log(xp.maximum(d1, eps)), xp.log(xp.maximum(dk, eps)),
             dk / xp.maximum(dc[:, min(p1, dc.shape[1] - 1)], eps),
             (dk - d1) / xp.maximum(dk, eps),
             (dc < dk[:, None]).sum(axis=1).astype(xp.float32),
             xp.log1p(round1_vectors.astype(xp.float32)), xp.log(xp.maximum(qnorm, eps))]
    return xp.stack(cols, axis=1).astype(xp.float32)


def ranks_of_true_neighbours(gt_lists: np.ndarray, probe_ids: np.ndarray) -> np.ndarray:
    """gt_lists: (nq, k) list id of each exact neighbour; probe_ids: (nq, P) lists in centroid order.
    Returns (nq, k) rank of each neighbour's list, P where it is beyond the probed range."""
    nq, P = probe_ids.shape
    match = probe_ids[:, None, :] == gt_lists[:, :, None]          # (nq, k, P)
    return np.where(match.any(axis=2), match.argmax(axis=2), P)


def m_needed(ranks: np.ndarray, recall: float = 1.0, p_max: int = P_MAX) -> np.ndarray:
    """Lists (in centroid order) a query must scan to reach `recall` of its k true neighbours."""
    k = ranks.shape[1]
    need = int(np.ceil(recall * k - 1e-9))
    r = np.sort(ranks, axis=1)[:, max(need, 1) - 1]
    return np.clip(r + 1, 1, p_max)


def recall_for_m(ranks: np.ndarray, m) -> np.ndarray:
    """Per-query recall@k when query i scans its first m[i] lists (exact distances inside lists)."""
    m = np.broadcast_to(np.asarray(m), (ranks.shape[0],))
    return (ranks < m[:, None]).mean(axis=1)


def vectors_for_m(cum_sizes: np.ndarray, m) -> np.ndarray:
    """cum_sizes: (nq, P+1) cumulative sizes of the lists in each query's centroid order."""
    m = np.broadcast_to(np.asarray(m), (cum_sizes.shape[0],)).astype(int)
    return cum_sizes[np.arange(cum_sizes.shape[0]), m]


def ratio_rule(dc: np.ndarray, dk: np.ndarray, tau: float, p1: int, p_max: int = P_MAX) -> np.ndarray:
    """No-ML baseline: scan every list whose centroid is closer than tau * (current k-th distance)."""
    n = (dc[:, :p_max] < tau * dk[:, None]).sum(axis=1)
    return np.clip(n, p1, p_max)


# ------------------------------------------------------------------ trees
def export_gbr(model) -> dict:
    """sklearn GradientBoostingRegressor -> flat arrays (one node table for all trees).
    Node rule: x[feature] <= threshold goes left; leaves have feature = -1 and carry `value`."""
    feat, thr, left, right, val, roots = [], [], [], [], [], []
    for est in model.estimators_[:, 0]:
        t = est.tree_
        base = len(feat)
        roots.append(base)
        leaf = t.children_left < 0
        feat += np.where(leaf, -1, t.feature).tolist()
        thr += t.threshold.astype(np.float32).tolist()
        left += np.where(leaf, -1, t.children_left + base).tolist()
        right += np.where(leaf, -1, t.children_right + base).tolist()
        val += (model.learning_rate * t.value[:, 0, 0]).astype(np.float32).tolist()
    init = float(model.init_.predict(np.zeros((1, model.n_features_in_)))[0])
    return {"init": init, "roots": roots, "feature": feat, "threshold": thr,
            "left": left, "right": right, "value": val, "n_features": int(model.n_features_in_)}


def export_hgb(model) -> dict:
    """sklearn HistGradientBoostingRegressor (squared_error) -> the same flat format as export_gbr.
    Uses the fitted predictors (stable layout since sklearn 1.0; tests check parity with predict)."""
    if getattr(model, "loss", "squared_error") != "squared_error":
        raise ValueError("only squared_error (identity link) can be exported")
    feat, thr, left, right, val, roots = [], [], [], [], [], []
    for (pred,) in model._predictors:
        n = pred.nodes
        base = len(feat)
        roots.append(base)
        leaf = n["is_leaf"].astype(bool)
        feat += np.where(leaf, -1, n["feature_idx"]).astype(int).tolist()
        thr += n["num_threshold"].astype(np.float32).tolist()
        left += np.where(leaf, -1, n["left"].astype(int) + base).tolist()
        right += np.where(leaf, -1, n["right"].astype(int) + base).tolist()
        val += n["value"].astype(np.float32).tolist()
    init = float(np.ravel(model._baseline_prediction)[0])
    return {"init": init, "roots": roots, "feature": feat, "threshold": thr,
            "left": left, "right": right, "value": val, "n_features": int(model.n_features_in_)}


def export_model(model) -> dict:
    from sklearn.ensemble import GradientBoostingRegressor
    return export_gbr(model) if isinstance(model, GradientBoostingRegressor) else export_hgb(model)


def tree_eval(trees: dict, X: np.ndarray) -> np.ndarray:
    """Reference evaluator for exported trees (the CUDA kernel must match it)."""
    feat, thr = np.asarray(trees["feature"]), np.asarray(trees["threshold"], dtype=np.float32)
    left, right = np.asarray(trees["left"]), np.asarray(trees["right"])
    val = np.asarray(trees["value"], dtype=np.float32)
    X = np.asarray(X, dtype=np.float32)
    out = np.full(X.shape[0], trees["init"], dtype=np.float64)
    rows = np.arange(X.shape[0])
    for root in trees["roots"]:
        node = np.full(X.shape[0], root)
        while True:
            inner = feat[node] >= 0
            if not inner.any():
                break
            f = np.where(inner, feat[node], 0)
            go_left = X[rows, f] <= thr[node]
            node = np.where(inner, np.where(go_left, left[node], right[node]), node)
        out += val[node]
    return out.astype(np.float32)


def predict_m(trees: dict, X: np.ndarray, margin: float, p1: int, p_max: int = P_MAX) -> np.ndarray:
    """Model predicts log2(lists needed); a margin > 1 trades work for recall."""
    m = np.ceil(margin * np.exp2(tree_eval(trees, X)))
    return np.clip(m, p1, p_max).astype(int)


# ------------------------------------------------------------------ gain model (reframed policy)
# Instead of "how many lists does this query need for full recall", predict for every candidate list
# how many of the query's true neighbours it holds. Then scan a list only while its predicted
# neighbours per vector scanned stays above one global threshold lambda: work goes where it finds the
# most neighbours, and expensive last neighbours are given up. One scalar knob, no per-batch sort.

PAIR_FEATURES = [*FEATURES, "rank", "log2_rank", "dcj_over_dc0", "dcj_over_dk", "dcj_minus_dc0_over_dk",
                 "log_list_size"]


LIST_FEATURES = ["outside_radius_over_dk", "subcentroid_min_over_dk", "subcentroid_min_over_dc0",
                 "log_radius"]


def list_features(xp, dc, dk, radius_ranked, submin_ranked, p1: int):
    """Optional richer per-(query, list) features from cheap per-list summaries:
    radius_ranked (nq, P): 90th-percentile distance (not squared) of members to their centroid;
    submin_ranked (nq, P): squared distance from the query to the nearest of the list's sub-centroids.
    Returns (nq, P - p1, 4)."""
    eps = xp.float32(1e-6)
    dc = dc.astype(xp.float32)
    dk = xp.where(xp.isfinite(dk), dk, dc[:, -1] * 4).astype(xp.float32)
    sk = xp.sqrt(xp.maximum(dk, eps))[:, None]
    r = radius_ranked[:, p1:].astype(xp.float32)
    sub = submin_ranked[:, p1:].astype(xp.float32)
    out = xp.sqrt(xp.maximum(dc[:, p1:], 0)) - r
    return xp.stack([out / sk, sub / xp.maximum(dk[:, None], eps), sub / xp.maximum(dc[:, :1], eps),
                     xp.log(xp.maximum(r, eps))], axis=2).astype(xp.float32)


def pair_features(xp, Xq, dc, dk, sizes_ranked, p1: int):
    """Per (query, candidate list rank j >= p1) features. Xq: (nq, 16) query features; dc: (nq, P)
    sorted centroid distances; dk: round-1 k-th distance; sizes_ranked: (nq, P) list sizes in centroid
    order. Returns (nq, P - p1, 22) float32."""
    eps = xp.float32(1e-6)
    nq, P = dc.shape
    dc = dc.astype(xp.float32)
    dk = xp.where(xp.isfinite(dk), dk, dc[:, -1] * 4).astype(xp.float32)
    j = xp.arange(p1, P, dtype=xp.float32)[None, :].repeat(nq, axis=0)
    dcj = dc[:, p1:]
    d0 = xp.maximum(dc[:, :1], eps)
    dkk = xp.maximum(dk[:, None], eps)
    own = xp.stack([j, xp.log2(j + 1), dcj / d0, dcj / dkk, (dcj - d0) / dkk,
                    xp.log1p(sizes_ranked[:, p1:].astype(xp.float32))], axis=2)
    return xp.concatenate([xp.broadcast_to(Xq[:, None, :], (nq, P - p1, Xq.shape[1])), own],
                          axis=2).astype(xp.float32)


def neighbours_per_rank(ranks: np.ndarray, P: int = P_MAX) -> np.ndarray:
    """(nq, P) number of true neighbours held by the list at each rank (labels for the gain model)."""
    out = np.zeros((ranks.shape[0], P + 1), dtype=np.float32)
    np.add.at(out, (np.repeat(np.arange(ranks.shape[0]), ranks.shape[1]), ranks.ravel()), 1)
    return out[:, :P]


def gain_m(gain, sizes_ranked, lam: float, p1: int, p_max: int = P_MAX, xp=np):
    """gain: (nq, P - p1) predicted neighbours in each candidate list (ranks p1..P-1).
    Each query scans the prefix that maximises  expected neighbours - lam * vectors scanned
    (the Lagrangian of 'fewest vectors for a mean recall'; one global lam, no per-batch sort).
    Returns lists per query (>= p1)."""
    g = xp.cumsum(xp.maximum(gain, 0), axis=1)
    c = xp.cumsum(sizes_ranked[:, p1:].astype(xp.float32), axis=1)
    score = xp.concatenate([xp.zeros((g.shape[0], 1), dtype=g.dtype), g - lam * c], axis=1)
    return xp.clip(p1 + score.argmax(axis=1), p1, p_max)  # column t of score: scan t extra lists


def best_allocation(ranks: np.ndarray, cum: np.ndarray, target: float, p1: int = 1) -> float:
    """Oracle: cheapest mean vectors scanned reaching `target` mean recall, scanning prefixes of each
    query's centroid order and buying neighbours in order of vectors-per-neighbour (greedy)."""
    import heapq
    nq, k = ranks.shape
    r = np.sort(ranks, axis=1)
    m = np.full(nq, p1)
    got = (r < p1).sum(1)
    total = cum[np.arange(nq), m].sum()
    need = target * nq * k - got.sum()
    P = cum.shape[1] - 1
    heap = []

    def push(i):
        if got[i] < k and r[i, got[i]] < P:
            t = r[i, got[i]] + 1
            gain = (r[i] < t).sum() - got[i]
            heapq.heappush(heap, ((cum[i, t] - cum[i, m[i]]) / gain, i, t, gain))
    for i in range(nq):
        push(i)
    while need > 0 and heap:
        _, i, t, gain = heapq.heappop(heap)
        total += cum[i, t] - cum[i, m[i]]
        m[i], got[i] = t, got[i] + gain
        need -= gain
        push(i)
    return total / nq if need <= 0 else float("nan")
