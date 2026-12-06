"""Draw the report figures from the CSVs in results/<dataset>/. No GPU needed.

    python -m bench.plots --dataset sift1m

Phase 0 figures (from baselines.csv):
  fig_qps_vs_batch.png   exact (flat) search throughput vs batch size, log-log
  fig_recall_qps.png     recall@10 vs queries/s for IVF, one line per method

Later phases add their CSVs (brute_batch.csv, ivf_sweep.csv, ...) to the same
readers, so the same figures gain the WarpRAG lines automatically.
Each fig_* function returns a matplotlib Figure (or None if its data is missing),
so the Gradio dashboard can reuse them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from bench import paths  # noqa: E402
from bench.plot_style import INK_MUTED, finish, method_style, new_figure  # noqa: E402

FLAT_CSVS = ("baselines.csv", "brute_batch.csv", "fused_batch.csv")
IVF_CSVS = ("baselines.csv", "ivf_sweep.csv")


def _read(res: Path, names) -> pd.DataFrame | None:
    """Concatenate CSVs; if a (method, batch, nprobe) point appears twice, the later file wins
    (e.g. fused_batch.csv re-measures the two-step engines in the same run as the fused one)."""
    frames = [pd.read_csv(res / n) for n in names if (res / n).is_file()]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    key = [c for c in ("method", "batch", "nprobe") if c in df]
    return df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)


def fig_qps_vs_batch(res: Path):
    df = _read(res, FLAT_CSVS)
    if df is None:
        return None
    df = df[df["nprobe"].isna()] if "nprobe" in df else df
    if df.empty:
        return None
    fig, ax = new_figure()
    for method, g in df.groupby("method", sort=False):
        g = g.sort_values("batch")
        ax.plot(g["batch"], g["qps"], label=method, **method_style(method))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    batches = sorted(df["batch"].unique())
    ax.set_xticks(batches, [str(int(b)) for b in batches])
    return finish(fig, ax, "Exact search throughput vs batch size",
                  "batch size (queries per call)", "queries per second (log)")


def fig_recall_qps(res: Path):
    df = _read(res, IVF_CSVS)
    if df is None or "nprobe" not in df:
        return None
    ivf = df[df["nprobe"].notna()]
    if ivf.empty:
        return None
    fig, ax = new_figure()
    for method, g in ivf.groupby("method", sort=False):
        g = g[g["batch"] == g["batch"].max()].sort_values("nprobe")
        style = method_style(method)
        ax.plot(g["recall10"], g["qps"], label=f"{method} (batch {int(g['batch'].iloc[0])})", **style)
        for _, r in g.iloc[[0, -1]].iterrows():  # label only the ends of each curve
            ax.annotate(f"nprobe={int(r['nprobe'])}", (r["recall10"], r["qps"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=7, color=INK_MUTED)
    flat = df[df["nprobe"].isna() & (df["device"] == "cuda")]
    for method, g in flat.groupby("method", sort=False):
        r = g.loc[g["batch"].idxmax()]
        style = method_style(method) | {"marker": "*", "markersize": 12, "linestyle": "none"}
        ax.plot([r["recall10"]], [r["qps"]], label=f"{method} (exact, batch {int(r['batch'])})", **style)
    ax.set_yscale("log")
    return finish(fig, ax, "Recall vs throughput (up and to the right is better)",
                  "recall@10", "queries per second (log)")


def fig_roofline(res: Path):
    """T4 roofline with each exact-search kernel plotted once per batch size (Phase 2)."""
    from bench.roofline import T4_PEAK_GBS, T4_PEAK_GFLOPS, T4_RIDGE

    p = res / "roofline.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    fig, ax = new_figure()
    lo, hi = min(0.1, df["ai"].min() / 2), max(4 * T4_RIDGE, df["ai"].max() * 2)
    xs = [lo, T4_RIDGE, hi]
    ax.plot(xs, [min(T4_PEAK_GFLOPS, T4_PEAK_GBS * x) for x in xs], color=INK_MUTED, linewidth=1.5,
            label=f"T4 roof ({T4_PEAK_GBS:.0f} GB/s, {T4_PEAK_GFLOPS / 1000:.1f} TFLOP/s FP32)")
    for method, g in df.groupby("method", sort=False):
        g = g.sort_values("batch")
        ax.plot(g["ai"], g["gflops"], label=method, **method_style(method))
        if method == "warprag-fused":  # label one line only, so labels don't pile up at B=1
            for _, r in g.iloc[[0, -1]].iterrows():
                ax.annotate(f"B={int(r['batch'])}", (r["ai"], r["gflops"]), textcoords="offset points",
                            xytext=(6, -12), fontsize=7, color=INK_MUTED)
    ax.axvline(T4_RIDGE, color=INK_MUTED, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    return finish(fig, ax, "Roofline: fused vs two-step exact search (compulsory-traffic model)",
                  "arithmetic intensity (FLOP per byte of modelled DRAM traffic, log)",
                  "achieved GFLOP/s (log)")


def fig_fused_speedup(res: Path):
    """Speedup of the fused kernel over each two-step variant, per batch size (Phase 2)."""
    p = res / "fused_batch.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p).pivot_table(index="batch", columns="method", values="qps")
    if "warprag-fused" not in df:
        return None
    fig, ax = new_figure()
    for other in ("warprag-twostep", "warprag-twostep-cublas"):
        if other in df:
            sp = df["warprag-fused"] / df[other]
            ax.plot(sp.index, sp.values, label=f"fused vs {other}", **method_style(other))
    ax.axhline(1.0, color=INK_MUTED, linewidth=1, linestyle=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(df.index), [str(int(b)) for b in df.index])
    return finish(fig, ax, "Fused distance + top-k: speedup over two-step (above 1 = fused wins)",
                  "batch size (queries per call)", "speedup (x)")


def fig_cluster_sizes(res: Path):
    """IVF list sizes, largest first: the load imbalance that Phase 4 targets."""
    frames = []
    if (res / "cluster_sizes.csv").is_file():
        frames.append(pd.read_csv(res / "cluster_sizes.csv"))
    if (res / "cluster_sizes_balance.csv").is_file():  # Phase 4's deliberately skewed index
        b = pd.read_csv(res / "cluster_sizes_balance.csv")
        b = b[b["clustering"] == "skewed"].assign(method="warprag-ivf skewed (no k-means iterations)")
        frames.append(b[["method", "list", "size"]])
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    fig, ax = new_figure()
    colors = {"warprag-ivf": "warprag-ivf-naive", "faiss-ivf": "faiss-ivf-gpu"}
    for method, g in df.groupby("method", sort=False):
        s = g["size"].sort_values(ascending=False).to_numpy()
        style = method_style(colors.get(method, "warprag-ivf-naive")) | {"marker": None}
        if "skewed" in method:
            style["linestyle"] = "--"
        ax.plot(range(1, len(s) + 1), s, label=f"{method} (max {s.max():,} = {s.max() / s.mean():.1f}x mean)",
                **style)
    mean = df.groupby("method")["size"].mean().iloc[0]
    ax.axhline(mean, color=INK_MUTED, linewidth=1, linestyle=":")
    ax.annotate(f"mean {mean:,.0f}", (len(s) * 0.75, mean), textcoords="offset points", xytext=(0, 4),
                fontsize=8, color=INK_MUTED)
    ax.set_xscale("log")
    return finish(fig, ax, "IVF list sizes, largest first (one GPU block scans one list)",
                  "list rank (log)", "vectors in list")


# ---------------------------------------------------------------- Phase 4: load balancing
MODE_METHOD = {"naive": "warprag-ivf-naive", "chunked": "warprag-ivf-chunked"}


def _balance_style(mode: str, clustering: str) -> dict:
    return method_style(MODE_METHOD[mode]) | {"linestyle": "-" if clustering == "kmeans" else "--",
                                              "marker": "o" if mode == "naive" else "D"}


def fig_balance_qps(res: Path):
    p = res / "balance.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    fig, ax = new_figure()
    for (cl, mode), g in df.groupby(["clustering", "mode"], sort=False):
        g = g.sort_values("batch")
        ax.plot(g["batch"], g["qps"], label=f"{mode} scan, {cl} index", **_balance_style(mode, cl))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    b = sorted(df["batch"].unique())
    ax.set_xticks(b, [str(int(x)) for x in b])
    npr = int(df["nprobe"].iloc[0])
    return finish(fig, ax, f"IVF throughput: naive vs chunked scan (nprobe {npr})",
                  "batch size (queries per call)", "queries per second (log)")


def fig_balance_p99(res: Path):
    p = res / "balance.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    if "lat_p99_ms" not in df:
        return None
    df = df[df["lat_p99_ms"].notna()]
    fig, ax = new_figure()
    groups = [(cl, b) for cl in df["clustering"].unique() for b in sorted(df["batch"].unique())]
    # dots, not bars: the values span ~2 orders of magnitude and need a log axis, where
    # bar lengths would misleadingly suggest a zero baseline
    for i, mode in enumerate(("naive", "chunked")):
        vals = []
        for cl, b in groups:
            m = df[(df["clustering"] == cl) & (df["batch"] == b) & (df["mode"] == mode)]["lat_p99_ms"]
            vals.append(float(m.iloc[0]) if len(m) else float("nan"))
        xs = [j + (i - 0.5) * 0.25 for j in range(len(groups))]
        ax.plot(xs, vals, linestyle="none", label=f"{mode} scan",
                **{k: v for k, v in _balance_style(mode, "kmeans").items() if k != "linestyle"})
    ax.set_xticks(range(len(groups)), [f"{cl}\nbatch {int(b)}" for cl, b in groups], fontsize=8)
    ax.set_yscale("log")
    return finish(fig, ax, "Tail latency per search call (p99, lower is better)", "", "p99 latency per call (ms, log)")


def _fig_timeline(res: Path, clustering: str):
    import matplotlib.pyplot as plt

    from bench.plot_style import style_axes
    from instrument.timeline import plot_gantt, summary

    files = {m: res / f"timeline_{clustering}_{m}.csv" for m in ("naive", "chunked")}
    if not all(f.is_file() for f in files.values()):
        return None
    dfs = {m: pd.read_csv(f) for m, f in files.items()}
    span = max(d["end_us"].max() for d in dfs.values())
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), dpi=150, sharex=True)
    for ax, (mode, d) in zip(axes, dfs.items()):
        style_axes(ax)
        s = summary(d)
        plot_gantt(ax, d, method_style(MODE_METHOD[mode])["color"],
                   f"{mode} scan: {s['blocks']} blocks, done at {s['span_us'] / 1e3:.2f} ms, "
                   f"SMs busy {100 * s['sm_busy_frac']:.0f}%, max block work {s['nvec_max_over_mean']:.1f}x mean")
        ax.set_ylabel("SM id", fontsize=9)
        ax.set_xlim(0, span * 1.02)
    axes[-1].set_xlabel("time since the first block started (µs)", fontsize=10)
    fig.suptitle(f"SM timeline of the IVF scan kernel, {clustering} index (one bar = one block)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_chunk_sweep(res: Path):
    p = res / "chunk_sweep.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    fig, ax = new_figure()
    for (cl, b), g in df.groupby(["clustering", "batch"], sort=False):
        g = g.sort_values("chunk")
        style = method_style("warprag-ivf-chunked") | {"linestyle": "-" if cl == "kmeans" else "--",
                                                       "marker": "o" if b == df["batch"].min() else "D"}
        ax.plot(g["chunk"], g["qps"], label=f"{cl} index, batch {int(b)}", **style)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    c = sorted(df["chunk"].unique())
    ax.set_xticks(c, [str(int(x)) for x in c])
    return finish(fig, ax, "Chunked scan: throughput vs chunk size", "chunk size (vectors per block)",
                  "queries per second (log)")


FIGURES = {
    "fig_qps_vs_batch.png": fig_qps_vs_batch,
    "fig_recall_qps.png": fig_recall_qps,
    "fig_roofline.png": fig_roofline,
    "fig_fused_speedup.png": fig_fused_speedup,
    "fig_cluster_sizes.png": fig_cluster_sizes,
    "fig_balance_qps.png": fig_balance_qps,
    "fig_balance_p99.png": fig_balance_p99,
    "fig_timeline_kmeans.png": lambda res: _fig_timeline(res, "kmeans"),
    "fig_timeline_skewed.png": lambda res: _fig_timeline(res, "skewed"),
    "fig_chunk_sweep.png": fig_chunk_sweep,
}


def make_all(res: Path, out: Path | None = None) -> list[Path]:
    import matplotlib.pyplot as plt

    out = out or res
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in FIGURES.items():
        fig = fn(res)
        if fig is None:
            print(f"  skipped {name} (no data yet)")
            continue
        path = out / name
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
        print(f"  wrote {path}")
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Draw WarpRAG figures from results CSVs.")
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--results", type=Path, default=None, help="results dir (default results/<dataset>)")
    args = ap.parse_args(argv)
    res = args.results or paths.results_dir(args.dataset)
    make_all(res)


if __name__ == "__main__":
    main()
