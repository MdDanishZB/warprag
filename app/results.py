"""Saved results for the dashboard: the SIFT1M benchmark CSVs and the demo snapshot.

Nothing here needs a GPU. Every headline number shown in the dashboard is computed
here from the files, so re-running the benchmarks updates the whole dashboard.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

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
