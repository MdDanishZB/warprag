"""A 2-D map of the knowledge base for the Try adaptive search tab: IVF groups as islands, passages around them.

For intuition, not distances: the 256 IVF group centroids are laid out with t-SNE (2-D, about a second for
256 points), and each passage is drawn at a fixed random offset around its own group's centroid, so groups read
as islands and a passage always appears at the same place. A question lands between its nearest centroids.
The page says so in a caption.

Pure NumPy + scikit-learn (CPU), so it is tested without a GPU. LiveLab.map_layout() builds it once per session
(the IVF index, and therefore its centroids, is rebuilt every session).
"""
from __future__ import annotations

import numpy as np

GRID = 1000          # map coordinates sent to the browser are integers in [0, GRID]
SAMPLE = 4000        # passages drawn as the background
MARGIN = 0.06


def centroid_layout(centroids: np.ndarray, seed: int = 0) -> np.ndarray:
    """(G, 2) in [MARGIN, 1 - MARGIN]: t-SNE of the (normalised) centroids; PCA if t-SNE is unavailable."""
    c = np.asarray(centroids, np.float32)
    c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
    g = len(c)
    xy = None
    if g >= 8:
        try:
            from sklearn.manifold import TSNE
            xy = TSNE(n_components=2, perplexity=min(15.0, (g - 1) / 3), init="pca", random_state=seed,
                      learning_rate="auto").fit_transform(c)
        except Exception:  # noqa: BLE001 - no scikit-learn: a linear projection still shows structure
            xy = None
    if xy is None:
        cc = c - c.mean(axis=0)
        _, _, vt = np.linalg.svd(cc, full_matrices=False)
        xy = cc @ vt[:2].T
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    xy = (xy - lo) / np.maximum(hi - lo, 1e-9)
    return (MARGIN + (1 - 2 * MARGIN) * xy).astype(np.float32)


def passage_positions(cxy: np.ndarray, list_of: np.ndarray, sizes: np.ndarray, seed: int = 0) -> np.ndarray:
    """(N, 2): each passage at a fixed random point of a disc around its group's centroid; bigger groups
    make bigger islands."""
    list_of = np.asarray(list_of)
    sizes = np.asarray(sizes, np.float64)
    rng = np.random.default_rng(seed)
    n = len(list_of)
    radius = 0.010 + 0.028 * np.sqrt(sizes / max(sizes.max(), 1.0))
    r = radius[list_of] * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    pos = cxy[list_of] + np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    return np.clip(pos, 0.0, 1.0).astype(np.float32)


def build_layout(centroids, list_of, sizes, sample: int = SAMPLE, seed: int = 0) -> dict:
    cxy = centroid_layout(centroids, seed)
    pxy = passage_positions(cxy, list_of, sizes, seed)
    rng = np.random.default_rng(seed + 1)
    idx = np.sort(rng.choice(len(pxy), min(sample, len(pxy)), replace=False))
    return {"cxy": cxy, "pxy": pxy, "sample": idx, "group": np.asarray(list_of)[idx].astype(np.int32)}


def query_xy(cxy: np.ndarray, probes, dist) -> list[float]:
    """Where a question lands: a soft average of its nearest centroids (closer ones weigh more)."""
    probes = np.asarray(probes)[:5]
    d = np.asarray(dist, np.float64)[:len(probes)]
    w = np.exp(-(d - d.min()) / max(float(d.min()) * 0.05, 1e-6))
    w = w / w.sum()
    return [float(v) for v in (w[:, None] * cxy[probes]).sum(axis=0)]


def _grid(xy) -> list[int]:
    return [int(round(v * GRID)) for v in np.asarray(xy, np.float64).ravel()]


def layout_payload(layout: dict) -> dict:
    """The static background (sent with every map update; ~40 KB of integers)."""
    spxy = layout["spxy"] if "spxy" in layout else layout["pxy"][layout["sample"]]
    return {"c": _grid(layout["cxy"]), "p": _grid(spxy), "pg": [int(g) for g in layout["group"]]}


def query_payload(layout: dict, x: dict, star) -> dict:
    """One question on the map: where it lands, its groups in rank order, the budget, and found passages."""
    pxy = layout["pxy"]
    exact = {int(i) for i in x.get("exact_ids", [])}

    def at(pid):
        return _grid(pxy[int(pid)])

    found = [[*at(p["id"]), int(int(p["id"]) in exact)] for p in x["passages"]["adaptive"]]
    return {"star": _grid(star), "probes": [int(g) for g in x["probes"]], "m": int(x["m_kernel"]),
            "p1": int(x["p1"]), "nprobe": int(x["plain_nprobe"]), "found": found,
            "exact": [at(p["id"]) for p in x["passages"]["exact"]]}


def layout_to_json(layout: dict, ids) -> dict:
    """For the snapshot (offline replay): the background plus the positions of the passages `ids` only."""
    pxy = layout["pxy"]
    return {"cxy": np.round(layout["cxy"], 4).tolist(), "group": [int(g) for g in layout["group"]],
            "spxy": np.round(pxy[layout["sample"]], 4).tolist(),
            "pos": {str(int(i)): [round(float(v), 4) for v in pxy[int(i)]] for i in sorted({int(i) for i in ids})}}


def layout_from_json(d: dict) -> dict:
    """Inverse of layout_to_json: `pxy` becomes {passage id: (x, y)} for the recorded passages."""
    return {"cxy": np.asarray(d["cxy"], np.float32), "spxy": np.asarray(d["spxy"], np.float32),
            "group": np.asarray(d["group"], np.int32),
            "pxy": {int(k): np.asarray(v, np.float32) for k, v in d["pos"].items()}}
