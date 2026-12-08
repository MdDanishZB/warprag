"""Saved results for the dashboard: the SIFT1M benchmark CSVs and the demo snapshot.

Nothing here needs a GPU. Every headline number shown in the dashboard is computed
here from the files, so re-running the benchmarks updates the whole dashboard.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bench import paths


def _csv(res: Path, name: str) -> pd.DataFrame | None:
    p = res / name
    return pd.read_csv(p) if p.is_file() else None


@dataclass
class Saved:
    """All saved results the dashboard can show without a GPU."""
    dataset: str = "sift1m"
    res: Path = field(init=False)
    demo: Path = field(init=False)

    def __post_init__(self):
        self.res = paths.results_dir(self.dataset)
        self.demo = paths.results_dir("demo")

    # ---------------------------------------------------------------- raw tables
    def table(self, name: str) -> pd.DataFrame | None:
        return _csv(self.res, name)

    def flat(self) -> pd.DataFrame | None:
        """Exact-search throughput rows (baselines + our engines), deduplicated like bench/plots.py."""
        from bench.plots import FLAT_CSVS, _read

        df = _read(self.res, FLAT_CSVS)
        if df is None:
            return None
        return df[df["nprobe"].isna()] if "nprobe" in df else df

    def ivf(self) -> pd.DataFrame | None:
        """Recall / throughput sweep over nprobe, ours and FAISS, plus FAISS-CPU."""
        frames = []
        sweep = self.table("ivf_sweep.csv")
        if sweep is not None:
            frames.append(sweep)
        base = self.table("baselines.csv")
        if base is not None:
            frames.append(base[base["method"].str.contains("ivf") & ~base["method"].isin(
                sweep["method"].unique() if sweep is not None else [])])
        return pd.concat(frames, ignore_index=True) if frames else None

    def timeline(self, clustering: str, mode: str) -> pd.DataFrame | None:
        return _csv(self.res, f"timeline_{clustering}_{mode}.csv")

    def meta(self) -> dict:
        p = self.res / "meta.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def run_label(self) -> str:
        m = self.meta()
        gpu = m.get("gpu", "GPU")
        date = str(m.get("timestamp", ""))[:10]
        return f"{gpu} · results from {date}" if date else gpu

    # ---------------------------------------------------------------- demo snapshot
    def snapshot(self, name: str):
        p = self.demo / name
        if not p.is_file():
            return None
        if p.suffix == ".json":
            return json.loads(p.read_text())
        return pd.read_csv(p)

    # ---------------------------------------------------------------- headline numbers
    def headlines(self) -> dict:
        """Numbers for the Overview cards. A key is missing when its source file is."""
        h: dict = {}
        fb = self.table("fused_batch.csv")
        if fb is not None:
            b1 = fb[fb["batch"] == 1].set_index("method")["qps"]
            if {"warprag-fused", "warprag-twostep"} <= set(b1.index):
                h["fused_speedup_b1"] = b1["warprag-fused"] / b1["warprag-twostep"]
                h["fused_qps_b1"] = b1["warprag-fused"]
        rl = self.table("roofline.csv")
        if rl is not None:
            r = rl[(rl["method"] == "warprag-fused") & (rl["batch"] == 1)]
            if len(r):
                h["fused_gbs_b1"] = float(r["model_gbs"].iloc[0])
        lat = self.table("latency.csv")
        if lat is not None:
            p50 = lat.set_index("method")["lat_p50_ms"]
            if "warprag-ivf-naive+graph" in p50 and "faiss-ivf-gpu" in p50:
                h["ivf_graph_p50"] = p50["warprag-ivf-naive+graph"]
                h["faiss_ivf_p50"] = p50["faiss-ivf-gpu"]
            if "warprag-ivf-naive" in p50 and "warprag-ivf-naive+graph" in p50:
                h["graph_gain"] = 1 - p50["warprag-ivf-naive+graph"] / p50["warprag-ivf-naive"]
        tv = self.table("timeline_validation.csv")
        if tv is not None:
            sk = tv[tv["clustering"] == "skewed"].set_index("mode")
            if {"naive", "chunked"} <= set(sk.index):
                h["sm_busy_naive"] = sk.loc["naive", "sm_busy_frac"]
                h["sm_busy_chunked"] = sk.loc["chunked", "sm_busy_frac"]
                h["tail_naive"] = sk.loc["naive", "tail_frac"]
                h["tail_chunked"] = sk.loc["chunked", "tail_frac"]
        flat = self.flat()
        if flat is not None:
            gpu = flat[flat["device"] == "cuda"]["qps"].max()
            cpu = flat[flat["device"] == "cpu"]["qps"].max()
            ours = flat[flat["method"] == "warprag-fused"]["qps"].max()  # our own kernel, no cuBLAS
            if gpu == gpu and cpu == cpu and cpu > 0:
                h["gpu_vs_cpu"] = gpu / cpu
                h["cpu_best_qps"] = cpu
                if ours == ours:
                    h["ours_vs_cpu"] = ours / cpu
                    h["ours_best_qps"] = ours
        sweep = self.table("ivf_sweep.csv")
        if sweep is not None:
            big = sweep[sweep["batch"] == sweep["batch"].max()]
            piv = big.pivot_table(index="nprobe", columns="method", values=["recall10", "qps"])
            if ("recall10", "warprag-ivf-naive") in piv and ("recall10", "faiss-ivf-gpu") in piv:
                h["recall_gap"] = float((piv["recall10"]["warprag-ivf-naive"]
                                         - piv["recall10"]["faiss-ivf-gpu"]).abs().max())
                if 16 in piv.index:
                    h["ivf_vs_faiss_qps"] = float(piv["qps"]["warprag-ivf-naive"][16]
                                                  / piv["qps"]["faiss-ivf-gpu"][16])
                    h["ivf_recall_16"] = float(piv["recall10"]["warprag-ivf-naive"][16])
        sc = self.table("scale.csv")
        if sc is not None:
            sc = sc[~sc["skipped"].astype(bool)]
            top = sc[sc["n"] == sc["n"].max()].set_index("method")["lat_p50_ms"]
            if {"warprag-fused", "warprag-ivf"} <= set(top.index):
                h["scale_n"] = int(sc["n"].max())
                h["scale_gap"] = top["warprag-fused"] / top["warprag-ivf"]
        pipe = self.snapshot("pipeline.json")
        if pipe:
            h["pipeline"] = pipe
        return h


def expected_index_gb(n: int, dim: int, method: str) -> float:
    """What an index must hold: vectors + norms (+ ids for IVF). For checking measured memory."""
    gb = n * dim * 4 / 1e9 + n * 4 / 1e9
    return gb + (n * 4 / 1e9 if "ivf" in method else 0.0)


# ---------------------------------------------------------------- Contribution C: adaptive IVF
ADAPTIVE_DATASETS = {  # results/<dataset> -> what the data is (dashboard radio label)
    "rag": "Wikipedia corpus (100k passages, real SQuAD questions)",
    "sift1m": "SIFT1M (1M image descriptors)",
}
ADAPTIVE_TARGETS = (0.90, 0.95, 0.98)
ADAPTIVE_POLICIES = ("plain", "fixed", "ratio", "gain")


@dataclass
class Adaptive:
    """Saved results of the `adaptive` benchmark section for one dataset."""
    dataset: str
    sweep: pd.DataFrame
    profile: pd.DataFrame | None
    per_query: pd.DataFrame | None
    timeline: dict          # {"naive": df, "chunked": df} or {}
    timeline_info: pd.DataFrame | None
    faiss: pd.DataFrame | None  # faiss-ivf-gpu rows of ivf_sweep.csv
    model: dict
    lists: pd.DataFrame | None = None  # lists per query (p10/p50/p90/p99) for every swept policy

    @property
    def label(self) -> str:
        return ADAPTIVE_DATASETS.get(self.dataset, self.dataset)

    @property
    def big(self) -> int:
        return int(self.sweep["batch"].max())

    def at(self, batch: int, policy: str) -> pd.DataFrame:
        return self.sweep[(self.sweep["batch"] == batch) & (self.sweep["policy"] == policy)].sort_values("recall10")


def load_adaptive(dataset: str) -> Adaptive | None:
    res = paths.results_dir(dataset)
    sweep = _csv(res, "adaptive_sweep.csv")
    if sweep is None:
        return None
    ivf = _csv(res, "ivf_sweep.csv")
    faiss = ivf[ivf["method"] == "faiss-ivf-gpu"] if ivf is not None else None
    tl = {m: _csv(res, f"timeline_adaptive_{m}.csv") for m in ("naive", "chunked")}
    mp = res / "adaptive_model.json"
    model = json.loads(mp.read_text()) if mp.is_file() else {}
    model.pop("trees", None)  # only the metadata is shown
    return Adaptive(dataset, sweep, _csv(res, "adaptive_profile.csv"), _csv(res, "adaptive_lists_per_query.csv"),
                    tl if all(v is not None for v in tl.values()) else {}, _csv(res, "adaptive_timeline.csv"),
                    faiss if faiss is not None and len(faiss) else None, model, _csv(res, "adaptive_lists.csv"))


def best_reaching(d: pd.DataFrame, target: float) -> pd.Series | None:
    """The fastest row of `d` whose recall@10 reaches `target` (the 'matched recall' comparison)."""
    d = d[d["recall10"] >= target]
    return d.loc[d["qps"].idxmax()] if len(d) else None


def matched_recall(a: Adaptive, batch: int | None = None, targets=ADAPTIVE_TARGETS) -> pd.DataFrame:
    """One row per (target, engine): best throughput reaching the target and the work it needed."""
    batch = batch or a.big
    rows = []
    for t in targets:
        for p in ADAPTIVE_POLICIES:
            r = best_reaching(a.at(batch, p), t)
            if r is not None:
                rows.append(dict(target=t, engine=p, qps=r["qps"], recall10=r["recall10"],
                                 avg_vectors=r["avg_vectors"], avg_lists=r["avg_lists"], param=r["param"]))
        if a.faiss is not None:
            r = best_reaching(a.faiss[a.faiss["batch"] == batch], t)
            if r is not None:
                rows.append(dict(target=t, engine="faiss", qps=r["qps"], recall10=r["recall10"],
                                 avg_vectors=float("nan"), avg_lists=r["nprobe"], param=r["nprobe"]))
    return pd.DataFrame(rows)


def _interp(curve: pd.DataFrame, recall: float, col: str) -> float | None:
    """`col` of a recall curve at `recall` (log-linear interpolation); None outside the measured range."""
    c = curve.sort_values("recall10")
    r, v = c["recall10"].to_numpy(float), np.log(c[col].to_numpy(float))
    if len(c) < 2 or recall < r[0] or recall > r[-1]:
        return None
    return float(np.exp(np.interp(recall, r, v)))


def _qps_at(curve: pd.DataFrame, recall: float) -> float | None:
    """Throughput a recall/qps curve reaches at `recall`; None outside its range."""
    return _interp(curve, recall, "qps")


def winning_band(a: Adaptive, batch: int | None = None) -> tuple[float, float] | None:
    """Recall range over which the learned policy is faster than both plain IVF and FAISS (where comparable)."""
    batch = batch or a.big
    rivals = [a.at(batch, "plain")] + ([a.faiss[a.faiss["batch"] == batch]] if a.faiss is not None else [])
    wins = []
    for _, g in a.at(batch, "gain").iterrows():
        others = [_qps_at(c, g["recall10"]) for c in rivals]
        if all(o is not None for o in others) and g["qps"] > max(others):
            wins.append(g["recall10"])
    return (min(wins), max(wins)) if wins else None


def adaptive_headline(a: Adaptive, target: float = 0.95) -> dict:
    """Matched-recall numbers for the cards: learned policy vs plain IVF and FAISS at `target`."""
    h = {"dataset": a.dataset, "label": a.label, "target": target, "batch": a.big}
    m = matched_recall(a, targets=(target,)).set_index("engine")
    if {"gain", "plain"} <= set(m.index):
        # Compare at exactly the learned policy's recall: the rivals' curves are interpolated between their
        # measured nprobe values (the "best setting reaching the target" in matched_recall can overshoot the
        # target by a whole nprobe step and so compare at different recalls).
        g, p = m.loc["gain"], m.loc["plain"]
        plain = a.at(a.big, "plain")
        pq = _qps_at(plain, g["recall10"])
        pv = _interp(plain, g["recall10"], "avg_vectors")
        if pq is not None and pv is not None:
            h.update(gain_qps=g["qps"], plain_qps=pq, speedup=g["qps"] / pq, vec_saving=1 - g["avg_vectors"] / pv,
                     gain_recall=g["recall10"], gain_lists=g["avg_lists"], plain_lists=_interp(plain, g["recall10"],
                                                                                              "avg_lists"),
                     plain_nprobe=int(p["param"]))
        if a.faiss is not None:  # FAISS was swept at powers of two only: interpolate at our recall
            f = _qps_at(a.faiss[a.faiss["batch"] == a.big], g["recall10"])
            if f is not None:
                h.update(faiss_qps=f, vs_faiss=g["qps"] / f)
    band = winning_band(a)
    if band:
        h["band"] = band
    if a.profile is not None:
        b1 = a.profile[a.profile["batch"] == 1].set_index("policy")
        if "gain" in b1.index:
            h["policy_ms_b1"] = float(b1.loc["gain", "policy_ms"])
        if "gain-unfused" in b1.index:
            h["policy_ms_b1_unfused"] = float(b1.loc["gain-unfused", "policy_ms"])
    one = a.sweep[a.sweep["batch"] == a.big]
    lat = one.groupby("policy")["lat_p50_ms"].median()
    if {"gain", "plain"} <= set(lat.index):
        h["p50_b1_gain"], h["p50_b1_plain"] = float(lat["gain"]), float(lat["plain"])
    if a.timeline_info is not None and len(a.timeline_info) >= 2:
        ti = a.timeline_info.set_index("mode")
        h["round2_ms"] = {m: float(ti.loc[m, "round2_ms"]) for m in ("naive", "chunked") if m in ti.index}
        h["round2_skew"] = {m: float(ti.loc[m, "nvec_max_over_mean"]) for m in ("naive", "chunked") if m in ti.index}
    if a.model:
        h["train_queries"] = a.model.get("train_queries")
    return h
