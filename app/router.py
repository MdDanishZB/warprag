"""The workload-aware router: picks normal IVF or adaptive IVF for a batch of questions, from measurements.

Adaptive IVF scans fewer vectors but pays a fixed ~1 ms for its model per call, so the faster engine depends
on how many questions arrive together. The router reads the measured sweep (bench/router_sweep.py:
q/s, p50/p99 latency and recall per engine and batch size), never a hard-coded threshold:
    1. eligible engines: recall >= min_recall and (optionally) p99 latency <= max_p99_ms at that batch;
    2. among them, the one with the higher q/s at this batch size (log-log interpolation between measured
       batch sizes; outside the measured range, the nearest one).
Pure pandas/NumPy: tested without a GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ENGINES = ("plain", "adaptive")
LABEL = {"plain": "normal IVF", "adaptive": "adaptive IVF"}
ENGINE_ID = {"plain": "warprag-ivf-chunked", "adaptive": "warprag-ivf-adaptive"}


def _interp(batches: np.ndarray, values: np.ndarray, b: float) -> float:
    """Log-log interpolation of a positive quantity measured at sorted batch sizes."""
    lb, lv = np.log(batches), np.log(np.maximum(values, 1e-12))
    return float(np.exp(np.interp(np.log(max(b, 1)), lb, lv)))


class Router:
    def __init__(self, sweep: pd.DataFrame, min_recall: float = 0.95, max_p99_ms: float | None = None):
        need = {"engine", "batch", "qps", "lat_p99_ms", "recall10"}
        if not need <= set(sweep.columns):
            raise ValueError(f"router sweep needs columns {sorted(need)}")
        self.df = sweep.sort_values(["engine", "batch"]).reset_index(drop=True)
        self.min_recall, self.max_p99_ms = float(min_recall), max_p99_ms
        self.recall = {e: float(g["recall10"].iloc[0]) for e, g in self.df.groupby("engine")}
        self.param = {e: g["param"].iloc[0] if "param" in g else None for e, g in self.df.groupby("engine")}
        self.batches = sorted(self.df["batch"].unique())

    def _curve(self, engine: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        g = self.df[self.df["engine"] == engine]
        return g["batch"].to_numpy(float), g[col].to_numpy(float)

    def estimate(self, engine: str, batch: int) -> dict:
        """Measured (interpolated) q/s, batch time and p99 latency of one engine at this batch size."""
        b, q = self._curve(engine, "qps")
        qps = _interp(b, q, batch)
        _, p99 = self._curve(engine, "lat_p99_ms")
        return {"qps": qps, "batch_ms": batch / qps * 1e3, "lat_p99_ms": _interp(b, p99, batch),
                "recall10": self.recall.get(engine, float("nan"))}

    def eligible(self, engine: str, batch: int) -> tuple[bool, str]:
        if engine not in self.recall:
            return False, "not measured"
        if self.recall[engine] < self.min_recall:
            return False, f"recall {self.recall[engine]:.3f} < {self.min_recall:.2f}"
        if self.max_p99_ms is not None and self.estimate(engine, batch)["lat_p99_ms"] > self.max_p99_ms:
            return False, f"p99 latency over {self.max_p99_ms:g} ms"
        return True, ""

    def choose(self, batch: int) -> dict:
        """{'engine', 'estimates', 'reason'} for a batch of `batch` questions."""
        est = {e: self.estimate(e, batch) for e in ENGINES if e in self.recall}
        ok = {e: self.eligible(e, batch) for e in est}
        cands = [e for e in est if ok[e][0]]
        if not cands:  # nothing meets the constraints: fall back to the higher recall, and say so
            pick = max(est, key=lambda e: est[e]["recall10"])
            return {"engine": pick, "estimates": est, "reason": "no engine meets the constraints; highest recall"}
        pick = max(cands, key=lambda e: est[e]["qps"])
        other = [e for e in est if e != pick]
        if other and ok[other[0]][0]:
            gain = est[pick]["qps"] / est[other[0]]["qps"]
            reason = f"{gain:.2f}× the q/s of {LABEL[other[0]]} at {batch:,} questions per batch (measured)"
        elif other:
            reason = f"{LABEL[other[0]]} is not eligible ({ok[other[0]][1]})"
        else:
            reason = "only engine measured"
        return {"engine": pick, "estimates": est, "reason": reason}

    def crossover(self) -> int | None:
        """Smallest measured batch size from which adaptive IVF is chosen at every larger measured size."""
        picks = [(b, self.choose(int(b))["engine"]) for b in self.batches]
        for i, (b, _) in enumerate(picks):
            if all(e == "adaptive" for _, e in picks[i:]):
                return int(b)
        return None
