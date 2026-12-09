"""The Adaptive Search Explorer's arithmetic: pure NumPy, so it is tested without a GPU.

LiveLab.explain (app/live.py) gathers, for one question, the arrays the GPU produced:
    probes     (P,)   the 64 nearest IVF groups (lists), nearest first
    sizes      (P,)   vectors in each of those groups
    pred       (P-p1,) the model's predicted true neighbours in each candidate group (ranks p1..P-1),
                       computed on the same (unfused) path as Gain.__call__
    m_kernel          the budget the fused policy kernel chose in the real search (AdaptiveIVF.last_m)
    exact_ids  (k,)   exact top-k passage ids (fused brute force)
    list_of    (N,)   group of every passage
and build() turns them into what the page shows.

Two separate steps, named as such on the page:
    1. the model predicts how many true neighbours each group holds (pred);
    2. the cost rule keeps the prefix of groups maximising  predicted neighbours - lam * vectors scanned
       (bench.adaptive_common.gain_m). The model does not predict the number of groups directly.

Oracle (exact-search minimum for this ranking):
    m* = max over the exact top-k of (rank of its group in this question's centroid order) + 1
i.e. the shortest prefix of the ranked groups holding every exact neighbour. It is the minimum for this
ranking, not the best possible set of groups. Recall is computed separately: the cost rule may stop
before m* on purpose and give up a far-away neighbour.
"""
from __future__ import annotations

import numpy as np

from bench.adaptive_common import gain_m, neighbours_per_rank, ranks_of_true_neighbours


def cost_curve(pred: np.ndarray, sizes: np.ndarray, lam: float, p1: int) -> np.ndarray:
    """(P - p1 + 1,) the cost rule's score for scanning p1 + t groups, t = 0..P-p1
    (same arithmetic as gain_m: cumulative max(pred, 0) - lam * cumulative vectors)."""
    pred = np.asarray(pred, np.float32)
    g = np.cumsum(np.maximum(pred, 0))
    c = np.cumsum(np.asarray(sizes[p1:], np.float32))
    return np.concatenate([[0.0], g - np.float32(lam) * c]).astype(np.float64)


def model_budget(pred: np.ndarray, sizes: np.ndarray, lam: float, p1: int, P: int) -> int:
    """Groups the cost rule keeps for one question (>= p1), via the production gain_m."""
    m = gain_m(np.asarray(pred, np.float32)[None, :], np.asarray(sizes)[None, :], lam, p1, P)
    return int(m[0])


def ranks(exact_ids: np.ndarray, list_of: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """(k,) rank of the group holding each exact neighbour in this question's order; P = beyond."""
    ids = np.asarray(exact_ids)
    ids = ids[ids >= 0]
    return ranks_of_true_neighbours(np.asarray(list_of)[ids][None, :], np.asarray(probes)[None, :])[0]


def oracle(r: np.ndarray, P: int) -> tuple[int, bool]:
    """(m*, beyond): shortest prefix of the ranked groups holding every exact neighbour, and whether
    some neighbour lies beyond the P candidate groups (then m* is reported as P and flagged)."""
    if len(r) == 0:
        return 0, False
    beyond = bool((r >= P).any())
    return (P if beyond else int(r.max()) + 1), beyond


def vectors(sizes: np.ndarray, m: int) -> int:
    """Vectors scanned when a question scans its first m groups."""
    return int(np.asarray(sizes[:m], np.int64).sum())


def recall(found_ids, exact_ids) -> float:
    ex = {int(i) for i in exact_ids if int(i) >= 0}
    return len(ex & {int(i) for i in found_ids if int(i) >= 0}) / max(len(ex), 1)


def build(*, probes, sizes, pred, lam: float, p1: int, m_kernel: int, exact_ids, list_of, adaptive_ids,
          plain_ids, plain_nprobe: int) -> dict:
    """Everything the explorer shows, as plain Python values (JSON-able, so the snapshot can store it)."""
    probes, sizes, pred = np.asarray(probes), np.asarray(sizes), np.asarray(pred, np.float32)
    P = len(probes)
    m_model = model_budget(pred, sizes, lam, p1, P)
    r = ranks(exact_ids, list_of, probes)
    m_star, beyond = oracle(r, P)
    true = neighbours_per_rank(r[None, :], P)[0] if len(r) else np.zeros(P, np.float32)
    score = cost_curve(pred, sizes, lam, p1)
    v_ad, v_plain = vectors(sizes, m_kernel), vectors(sizes, plain_nprobe)
    return {
        "lam": float(lam), "p1": int(p1), "P": int(P), "plain_nprobe": int(plain_nprobe),
        "probes": probes.astype(int).tolist(), "sizes": sizes.astype(int).tolist(),
        "pred": [None] * p1 + [float(x) for x in pred],          # per rank; round-1 groups have no prediction
        "true": [int(x) for x in true],                           # exact neighbours per rank
        "score": [float(x) for x in score],                       # score[t] = scanning p1 + t groups
        "m_model": m_model, "m_kernel": int(m_kernel), "decision_matches": m_model == int(m_kernel),
        "m_oracle": m_star, "oracle_beyond": beyond,
        "vectors_adaptive": v_ad, "vectors_plain": v_plain, "vectors_oracle": vectors(sizes, m_star),
        "vectors_saved": 1 - v_ad / v_plain if v_plain else 0.0,
        "groups_saved": 1 - int(m_kernel) / plain_nprobe if plain_nprobe else 0.0,
        "recall_adaptive": recall(adaptive_ids, exact_ids), "recall_plain": recall(plain_ids, exact_ids),
        "k": int((np.asarray(exact_ids) >= 0).sum()),
    }


def verdict(x: dict) -> str:
    """One plain sentence comparing the model's budget with the oracle and the recall it reached."""
    k, found = x["k"], round(x["recall_adaptive"] * x["k"])
    d = x["m_kernel"] - x["m_oracle"]
    if x["oracle_beyond"]:
        where = f"one of its true neighbours lies beyond the {x['P']} candidate groups"
    elif d < 0:
        where = f"the model stopped {-d} group{'s' if d != -1 else ''} before the oracle"
    elif d > 0:
        where = f"the model scanned {d} group{'s' if d != 1 else ''} more than the oracle needed"
    else:
        where = "the model stopped exactly at the oracle"
    return f"{where[0].upper()}{where[1:]} and found {found} of the {k} exact neighbours."


# ---------------------------------------------------------------- Ask tab: retrieval inspection
def inspect(passages: list[dict], exact_ids, list_of=None, probes=None, scanned: int | None = None,
            total: int | None = None) -> dict:
    """Mark each retrieved passage: also in the exact top-k or not, and (IVF engines) which of the question's
    nearest groups it came from. Returns annotated copies plus a summary for the header line."""
    exact = [int(i) for i in exact_ids if int(i) >= 0]
    ex = set(exact)
    rank_of = {int(g): r for r, g in enumerate(probes)} if probes is not None else {}
    out = []
    for p in passages:
        q = dict(p)
        q["exact"] = int(p["id"]) in ex
        if list_of is not None and probes is not None:
            r = rank_of.get(int(list_of[int(p["id"])]))
            q["where"] = (f"group #{r + 1} of the {scanned} searched" if r is not None
                          else "group outside the searched ones")
        out.append(q)
    found = sum(q["exact"] for q in out)
    return {"passages": out, "exact_ids": exact, "found": found, "k": len(exact),
            "groups_scanned": scanned, "groups_total": total}
