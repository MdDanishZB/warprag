"""Traffic and FLOP model for exact search, and roofline points (Phase 2, Contribution A).

Per search call with B queries, N database vectors of dimension d, top-k:

    FLOPs         2 * B * N * d                       (one multiply-add per element)
    fused bytes   4*N*d + 4*N + 4*B*d + 8*B*k         database + norms + queries + results
    two-step      fused bytes + 2 * 4*B*N             the distance matrix is written, then read

So arithmetic intensity (FLOPs per byte of DRAM traffic) is about B/2 for the
fused kernel, growing with the batch, while for two-step it is capped near
d/4 (= 32 for SIFT's d = 128) however large the batch: the distance matrix
grows as fast as the work does.

This is a *compulsory-traffic model*: it assumes the database is read from
DRAM once per call (the L2 cache absorbs re-reads across query tiles) and
ignores cache effects. Kaggle does not expose hardware counters, so it is a
model, not a measurement. The gap between the model and the measured time
is itself worth reporting.
"""
from __future__ import annotations

import math

import pandas as pd

T4_PEAK_GFLOPS = 8100.0  # FP32, no tensor cores
T4_PEAK_GBS = 320.0
T4_RIDGE = T4_PEAK_GFLOPS / T4_PEAK_GBS  # ~25 FLOP/byte

# methods whose pipeline writes and re-reads a (batch x database) distance matrix
MATERIALISES_DISTANCES = ("warprag-twostep", "warprag-twostep-cublas", "torch-flat-gpu")
MODELLED = MATERIALISES_DISTANCES + ("warprag-fused",)


def flops(B: int, N: int, d: int) -> float:
    return 2.0 * B * N * d


def bytes_model(method: str, B: int, N: int, d: int, k: int = 10) -> float:
    base = 4.0 * N * d + 4.0 * N + 4.0 * B * d + 8.0 * B * k
    if method in MATERIALISES_DISTANCES:
        base += 2 * 4.0 * B * N
    return base


def roofline_rows(df: pd.DataFrame, N: int, d: int, k: int = 10) -> pd.DataFrame:
    """Turn throughput rows (method, batch, n_queries, total_ms) into roofline points."""
    rows = []
    for _, r in df.iterrows():
        if r["method"] not in MODELLED:
            continue
        B = int(r["batch"])
        calls = math.ceil(r["n_queries"] / B)
        t = r["total_ms"] / 1e3 / calls  # seconds per call
        f, b = flops(B, N, d), bytes_model(r["method"], B, N, d, k)
        rows.append({"method": r["method"], "batch": B, "flops": f, "bytes_model": b,
                     "ai": f / b, "sec_per_call": t, "gflops": f / t / 1e9,
                     "model_gbs": b / t / 1e9,
                     "roof_gflops": min(T4_PEAK_GFLOPS, T4_PEAK_GBS * f / b)})
    return pd.DataFrame(rows)
