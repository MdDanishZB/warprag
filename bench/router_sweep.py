"""Measured crossover for the dashboard's router: normal IVF vs adaptive IVF at equal recall, per batch size.

    python -m bench.router_sweep              # Kaggle T4, ~1 min; writes results/rag/router_sweep.csv

Adaptive IVF pays a fixed ~1 ms for its model per call, so it loses on small batches and wins on large ones
(Contribution C results). The router (app/router.py) picks the faster engine per batch size from this table,
never from a hard-coded threshold. Both engines search the same index (the adaptive engine's CudaIVF):
    adaptive   the learned policy at the model's lambda for recall 0.95 (lam_recall95)
    plain      normal IVF at the smallest nprobe whose recall is >= the adaptive recall (equal or better
               recall, so the comparison never favours adaptive IVF)
on the SQuAD test questions (rag/queries.py), with exact top-10 ground truth.

Columns: engine, param, batch, n_queries, qps, total_ms, lat_p50_ms, lat_p99_ms, recall10, gpu, created.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BATCHES = (1, 4, 8, 16, 32, 64, 128, 256, 1024, 4096)
NPROBES = (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64)
K = 10


def sweep_path() -> Path:
    from bench import paths
    return paths.results_dir("rag") / "router_sweep.csv"


def matched_nprobe(ivf, Q, gt, target: float, k: int = K) -> tuple[int, float]:
    """Smallest nprobe whose recall@k on Q reaches `target` (64 if none does)."""
    from baselines.common import to_numpy
    from bench.ground_truth import recall_at_k

    for p in NPROBES:
        r = recall_at_k(to_numpy(ivf.search(Q, k, nprobe=p)[1]), gt, k)
        if r >= target:
            return p, r
    return NPROBES[-1], r


def engines(adaptive, Q, gt, k: int = K) -> dict:
    """{'adaptive': (searcher, lam, recall), 'plain': (searcher, nprobe, recall)} on the same index."""
    from baselines.common import to_numpy
    from bench.ground_truth import recall_at_k

    r_ad = recall_at_k(to_numpy(adaptive.search(Q, k)[1]), gt, k)
    plain = adaptive.base.with_mode("chunked")
    p, r_pl = matched_nprobe(plain, Q, gt, r_ad, k)
    plain.set_nprobe(p)
    return {"adaptive": (adaptive, float(adaptive.policy.lam), r_ad), "plain": (plain, p, r_pl)}


def sweep(adaptive, Q, gt, batches=BATCHES, quick: bool = False, progress=None) -> pd.DataFrame:
    """Measure both engines at every batch size. Q: device array of test questions; gt: (n, >=k) numpy."""
    from bench.run_bench import measure_latency, measure_throughput

    gt = np.asarray(gt)[:, :K]
    eng = engines(adaptive, Q, gt)
    rows = []
    for b in batches:
        nq = min(Q.shape[0], max(256 if quick else 512, 16 * b))
        calls = max(5 if quick else 10, min(60 if quick else 150, 4096 // b))
        for name, (s, param, recall) in eng.items():
            if progress:
                progress(f"batch {b:,}: {name}")
            t = measure_throughput(s, Q[:nq], gt[:nq], K, b, repeat=2 if quick else 3)
            lat = measure_latency(s, Q[:nq], K, b, n_calls=calls, warmup=3)
            rows.append({"engine": name, "param": param, "batch": b, "n_queries": nq, "qps": t["qps"],
                         "total_ms": t["total_ms"], "lat_p50_ms": lat["lat_p50_ms"], "lat_p99_ms": lat["lat_p99_ms"],
                         "recall10": recall})
    df = pd.DataFrame(rows)
    df["gpu"], df["created"] = _gpu_name(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    return df


def _gpu_name() -> str:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:
        return "GPU"


def test_questions(n: int = 4096):
    """(embeddings, exact top-10) of the SQuAD test questions (the first rows of rag/queries.py's files)."""
    from rag.queries import queries_paths
    p = queries_paths()
    return np.load(p["emb"])[:n], np.load(p["gt"])[:n, :K]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from baselines.common import to_device
    from rag.embed import embeddings_path
    from rag.pipeline import ENGINE_FACTORIES

    from app.router import Router

    adaptive = ENGINE_FACTORIES["warprag-ivf-adaptive"]()
    adaptive.build(np.load(embeddings_path()))
    q, gt = test_questions()
    df = sweep(adaptive, to_device(q), gt, quick=a.quick, progress=print)
    out = sweep_path()
    df.to_csv(out, index=False)
    r = Router(df)
    print(df.pivot(index="batch", columns="engine", values="qps").round(0).to_string())
    print(f"recall: adaptive {r.recall['adaptive']:.3f}, plain {r.recall['plain']:.3f} (nprobe {r.param['plain']})")
    print(f"crossover: adaptive IVF is faster from batch {r.crossover()} on" if r.crossover()
          else "adaptive IVF is never faster in this sweep")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
