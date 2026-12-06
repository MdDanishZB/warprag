"""SM timeline: which block ran on which SM, when, and how much work it did (Phase 4).

The instrumented scan kernels write one record per block,
[SM id, start ns, end ns, vectors scanned] (kernels/common.cuh, wr_record_block).
This module turns those records into a table, a Gantt chart with one row per
SM, and summary numbers. No GPU needed: it works on saved CSVs.

An SM runs several blocks at once, so each SM row is split into lanes:
overlapping blocks on the same SM go to different lanes (greedy: a block
takes the first lane that is free at its start time).

What it shows: how blocks were scheduled and how their work was distributed.
What it does not show: occupancy, warp stalls or memory throughput. The
records add a little work per block; compare instrumented and plain kernel
times (bench section `balance` does) and report the overhead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_frame(tl: np.ndarray) -> pd.DataFrame:
    """Records (n_blocks x 4, uint64) -> DataFrame with times in microseconds from the first start."""
    tl = np.asarray(tl, dtype=np.uint64).reshape(-1, 4)
    start = tl[:, 1].astype(np.int64)
    end = tl[:, 2].astype(np.int64)
    t0 = start.min() if len(start) else 0
    df = pd.DataFrame({"block": np.arange(len(tl)), "smid": tl[:, 0].astype(np.int64),
                       "start_us": (start - t0) / 1e3, "end_us": (end - t0) / 1e3,
                       "nvec": tl[:, 3].astype(np.int64)})
    df["dur_us"] = df["end_us"] - df["start_us"]
    return df


def assign_lanes(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `lane` column: blocks that overlap in time on one SM get different lanes."""
    df = df.copy()
    lanes = np.zeros(len(df), dtype=np.int64)
    for _, g in df.sort_values(["smid", "start_us"]).groupby("smid", sort=False):
        lane_end: list[float] = []
        for idx, s, e in zip(g.index, g["start_us"], g["end_us"]):
            for li, le in enumerate(lane_end):
                if le <= s:
                    lane_end[li] = e
                    lanes[df.index.get_loc(idx)] = li
                    break
            else:
                lane_end.append(e)
                lanes[df.index.get_loc(idx)] = len(lane_end) - 1
    df["lane"] = lanes
    return df


def _union_length(intervals: np.ndarray) -> float:
    if len(intervals) == 0:
        return 0.0
    iv = intervals[np.argsort(intervals[:, 0])]
    total, cs, ce = 0.0, iv[0, 0], iv[0, 1]
    for s, e in iv[1:]:
        if s > ce:
            total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return total + ce - cs


def summary(df: pd.DataFrame, sm_count: int = 40) -> dict:
    """Span, SM busy fraction, tail, and per-block duration / work statistics."""
    if df.empty:
        return {"blocks": 0}
    span = float(df["end_us"].max())
    busy = [_union_length(g[["start_us", "end_us"]].to_numpy()) for _, g in df.groupby("smid")]
    t90 = float(np.percentile(df["end_us"], 90))
    return {
        "blocks": int(len(df)),
        "sms_used": int(df["smid"].nunique()),
        "span_us": span,
        # share of (SMs x span) during which an SM had at least one block running
        "sm_busy_frac": float(sum(busy) / (sm_count * span)) if span > 0 else 0.0,
        # time after 90% of blocks had finished: the straggler tail
        "tail_us": span - t90,
        "tail_frac": (span - t90) / span if span > 0 else 0.0,
        "dur_p50_us": float(df["dur_us"].median()),
        "dur_p99_us": float(np.percentile(df["dur_us"], 99)),
        "dur_max_us": float(df["dur_us"].max()),
        "nvec_mean": float(df["nvec"].mean()),
        "nvec_max": int(df["nvec"].max()),
        "nvec_max_over_mean": float(df["nvec"].max() / max(df["nvec"].mean(), 1e-9)),
    }


def plot_gantt(ax, df: pd.DataFrame, color: str, title: str = "") -> None:
    """One row per SM (y = SM id), lanes stacked inside the row, x = time in microseconds."""
    df = assign_lanes(df) if "lane" not in df else df
    nl = int(df["lane"].max()) + 1 if len(df) else 1
    h = 0.9 / nl
    for (sm, lane), g in df.groupby(["smid", "lane"]):
        ax.broken_barh(list(zip(g["start_us"], g["dur_us"].clip(lower=1e-3))),
                       (sm - 0.45 + lane * h, h * 0.9), facecolors=color, linewidth=0)
    ax.set_ylim(-1, int(df["smid"].max()) + 1 if len(df) else 1)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
