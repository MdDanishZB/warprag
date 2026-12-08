"""Draw the report figures from the CSVs in results/<dataset>/. No GPU needed.

    python -m bench.plots --dataset sift1m

Figures (build plan, Phase 5) and the CSVs they read:
  1 fig_recall_qps.png        recall@10 vs QPS (baselines, ivf_sweep)         main result
  2 fig_qps_vs_batch.png      exact-search QPS vs batch (baselines, brute_batch, fused_batch)
  3 fig_roofline.png          roofline (roofline);  fig_fused_speedup.png (fused_batch)
  4 fig_cluster_sizes.png, fig_balance_qps.png, fig_balance_p99.png,
    fig_timeline_{kmeans,skewed}.png, fig_chunk_sweep.png                    (Phase 4 CSVs)
  5 fig_scale.png             latency vs database size (scale)
  6 table_build_memory.md     build time and memory (build_*, scale)
  + fig_latency.png           single-query p50/p99 incl. CUDA Graphs (latency)

A figure whose data is missing is skipped. Each fig_* function returns a
matplotlib Figure (or None), so the Gradio dashboard can reuse them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench import paths  # noqa: E402
from bench.plot_style import INK, INK_MUTED, finish, method_style, new_figure  # noqa: E402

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
    files = {m: res / f"timeline_{clustering}_{m}.csv" for m in ("naive", "chunked")}
    return _gantt_pair(files, f"SM timeline of the IVF scan kernel, {clustering} index (one bar = one block)")


def _gantt_pair(files: dict, suptitle: str, label: str = "scan"):
    import matplotlib.pyplot as plt

    from bench.plot_style import style_axes
    from instrument.timeline import plot_gantt, summary

    if not all(f.is_file() for f in files.values()):
        return None
    dfs = {m: pd.read_csv(f) for m, f in files.items()}
    span = max(d["end_us"].max() for d in dfs.values())
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), dpi=150, sharex=True)
    for ax, (mode, d) in zip(axes, dfs.items()):
        style_axes(ax)
        s = summary(d)
        plot_gantt(ax, d, method_style(MODE_METHOD[mode])["color"],
                   f"{mode} {label}: {s['blocks']} blocks, done at {s['span_us'] / 1e3:.2f} ms, "
                   f"SMs busy {100 * s['sm_busy_frac']:.0f}%, max block work {s['nvec_max_over_mean']:.1f}x mean")
        ax.set_ylabel("SM id", fontsize=9)
        ax.set_xlim(0, span * 1.02)
    axes[-1].set_xlabel("time since the first block started (µs)", fontsize=10)
    fig.suptitle(suptitle, fontsize=11, x=0.01, ha="left")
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
    # the four lines span the whole height, so the legend goes under the axes
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return finish(fig, ax, "Chunked scan: throughput vs chunk size", "chunk size (vectors per block)",
                  "queries per second (log)", legend=False)


# ---------------------------------------------------------------- Phase 5: latency, scale, tables
def fig_latency(res: Path):
    """Single-query latency per method: p50 (filled) and p99 (open), log scale; graph = CUDA Graph replay."""
    p = res / "latency.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p).sort_values("lat_p50_ms", ascending=False).reset_index(drop=True)
    fig, ax = new_figure(7.5, 0.42 * len(df) + 1.6)
    for i, r in df.iterrows():
        base = r["method"].replace("+graph", "")
        color = method_style(base)["color"]
        ax.plot([r["lat_p50_ms"], r["lat_p99_ms"]], [i, i], color=color, linewidth=1.5)
        ax.plot(r["lat_p50_ms"], i, marker="o", markersize=7, color=color, linestyle="none")
        ax.plot(r["lat_p99_ms"], i, marker="o", markersize=7, markerfacecolor="white", color=color,
                linestyle="none")
        ax.annotate(f"{r['lat_p50_ms']:.2f}", (r["lat_p50_ms"], i), textcoords="offset points",
                    xytext=(-4, 6), ha="right", fontsize=7, color=INK_MUTED)
    # legend in neutral ink: the marker fill (not the colour) is what p50 / p99 means
    ax.plot([], [], marker="o", markersize=7, color=INK_MUTED, linestyle="none", label="p50")
    ax.plot([], [], marker="o", markersize=7, markerfacecolor="white", color=INK_MUTED, linestyle="none",
            label="p99")
    labels = [f"{m}  ({k})" for m, k in zip(df["method"], df["kind"])]
    ax.set_yticks(range(len(df)), labels, fontsize=8)
    ax.set_xscale("log")
    ax.grid(True, axis="x")
    return finish(fig, ax, "Single-query latency (one query per call; dot = p50, ring = p99)",
                  "milliseconds per call (log)", "")


def fig_scale(res: Path):
    p = res / "scale.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    df = df[df["skipped"] == False]  # noqa: E712
    if df.empty:
        return None
    style_of = {"warprag-fused": "warprag-fused", "warprag-twostep": "warprag-twostep",
                "warprag-ivf": "warprag-ivf-naive"}
    fig, ax = new_figure()
    for method, g in df.groupby("method", sort=False):
        g = g.sort_values("n")
        ax.plot(g["n"] / 1e6, g["lat_p50_ms"], label=f"{method} (batch 1, p50)", **method_style(style_of[method]))
        r = g.iloc[-1]
        ax.annotate(f"{r['lat_p50_ms']:.2f} ms", (r["n"] / 1e6, r["lat_p50_ms"]), textcoords="offset points",
                    xytext=(6, 0), fontsize=7, color=INK_MUTED, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import NullFormatter

    sizes = sorted(df["n"].unique() / 1e6)
    ax.set_xticks(sizes, [f"{s:g}M" for s in sizes])
    ax.xaxis.set_minor_formatter(NullFormatter())
    return finish(fig, ax, "Search latency vs database size (synthetic 128-d)",
                  "database size (vectors, log)", "batch-1 latency, p50 (ms, log)")


# ---------------------------------------------------------------- Contribution C: adaptive IVF
ADAPTIVE_STYLE = {
    "plain": ("warprag-ivf-chunked", "-", "o", "fixed nprobe (one round)"),
    "fixed": ("warprag-ivf-chunked", ":", ".", "fixed budget, two rounds"),
    "ratio": (None, "--", "^", "ratio rule (no ML), two rounds"),
    "gain": ("warprag-ivf-adaptive", "-", "o", "learned per-query budget (ours)"),
}


def _adaptive(res: Path):
    p = res / "adaptive_sweep.csv"
    return pd.read_csv(p) if p.is_file() else None


def _adaptive_plot(ax, d, x: str):
    for policy, (method, ls, mk, label) in ADAPTIVE_STYLE.items():
        g = d[d["policy"] == policy].sort_values(x)
        if g.empty:
            continue
        color = method_style(method)["color"] if method else INK_MUTED
        ax.plot(g[x], g["recall10"], linestyle=ls, marker=mk, color=color, lw=2, ms=5, label=label)


def fig_adaptive_recall_cost(res: Path):
    df = _adaptive(res)
    if df is None:
        return None
    d = df[df["batch"] == df["batch"].max()]
    fig, ax = new_figure()
    _adaptive_plot(ax, d[d["policy"] != "fixed"], "avg_vectors")
    ax.set_xscale("log")
    ax.set_ylim(max(0.5, d["recall10"].min() - 0.02), 1.005)
    return finish(fig, ax, "Work needed for each recall (left is better)",
                  "vectors scanned per query (mean, log)", "recall@10")


def _fig_adaptive_qps(res: Path, which: str):
    df = _adaptive(res)
    if df is None:
        return None
    batch = df["batch"].max() if which == "big" else df["batch"].min()
    d = df[df["batch"] == batch]
    fig, ax = new_figure()
    for policy, (method, ls, mk, label) in ADAPTIVE_STYLE.items():
        g = d[d["policy"] == policy].sort_values("recall10")
        if not g.empty:
            color = method_style(method)["color"] if method else INK_MUTED
            ax.plot(g["recall10"], g["qps"], linestyle=ls, marker=mk, color=color, lw=2, ms=5, label=label)
    ivf = _read(res, IVF_CSVS)
    if ivf is not None and "nprobe" in ivf:
        f = ivf[(ivf["method"] == "faiss-ivf-gpu") & (ivf["batch"] == batch)].sort_values("recall10")
        if len(f):
            ax.plot(f["recall10"], f["qps"], label="FAISS IVF (GPU)", **method_style("faiss-ivf-gpu"))
    ax.set_yscale("log")
    ax.set_xlim(max(0.5, d["recall10"].min() - 0.02), 1.0)
    return finish(fig, ax, f"Recall vs throughput, batch {int(batch)} (up and right is better)",
                  "recall@10", "queries per second (log)")


def fig_adaptive_lists(res: Path):
    p, df = res / "adaptive_lists_per_query.csv", _adaptive(res)
    if not p.is_file() or df is None:
        return None
    q = pd.read_csv(p)
    big = df[df["batch"] == df["batch"].max()]
    g = big[big["policy"] == "gain"]
    target = g.loc[(g["avg_lists"] - q["lists"].mean()).abs().idxmin(), "recall10"]
    plain = big[(big["policy"] == "plain") & (big["recall10"] >= target)]
    fig, ax = new_figure(7.0, 3.8)
    bins = np.arange(0.5, q["lists"].max() + 1.5)
    ax.hist(q["lists"], bins=bins, color=method_style("warprag-ivf-adaptive")["color"], alpha=0.85,
            label=f"learned: mean {q['lists'].mean():.1f} lists")
    if len(plain):
        m = int(plain["param"].min())
        ax.axvline(m, color=method_style("warprag-ivf-chunked")["color"], lw=2, ls="--",
                   label=f"fixed nprobe for the same recall: {m}")
    return finish(fig, ax, f"Lists scanned per query at recall {target:.3f}", "lists scanned", "queries")


FIGURES_ADAPTIVE = {
    "fig_adaptive_recall_cost.png": fig_adaptive_recall_cost,
    "fig_adaptive_recall_qps.png": lambda res: _fig_adaptive_qps(res, "big"),
    "fig_adaptive_recall_qps_b16.png": lambda res: _fig_adaptive_qps(res, "small"),
    "fig_adaptive_lists.png": fig_adaptive_lists,
    "fig_timeline_adaptive.png": lambda res: _gantt_pair(
        {m: res / f"timeline_adaptive_{m}.csv" for m in ("naive", "chunked")},
        "Round 2 of the adaptive search: per-query budgets differ (one bar = one block)", "round 2"),
}


def make_tables(res: Path, out: Path | None = None) -> list[Path]:
    """Markdown tables for the report: build time and GPU memory per index."""
    out = out or res
    frames = [pd.read_csv(res / f) for f in ("build_baselines.csv", "build_fused.csv", "build_ivf.csv")
              if (res / f).is_file()]
    written = []
    if frames:
        b = pd.concat(frames, ignore_index=True).drop_duplicates("method", keep="last")
        b = b[b["device"] == "cuda"][["method", "build_s", "gpu_mem_mb"]].sort_values("method")
        lines = ["| Index (SIFT1M) | Build time (s) | GPU memory (MB) |", "|---|---|---|"]
        lines += [f"| {r.method} | {r.build_s:.2f} | {r.gpu_mem_mb:,.0f} |" for r in b.itertuples()]
        if (res / "scale.csv").is_file():
            s = pd.read_csv(res / "scale.csv")
            s = s[s["skipped"] == False]  # noqa: E712
            lines += ["", "| Synthetic size | Method | Build time (s) | Index memory (GB) |", "|---|---|---|---|"]
            lines += [f"| {int(r.n):,} | {r.method} | {r.build_s:.1f} | {r.index_gb:.2f} |"
                      for r in s.sort_values(["n", "method"]).itertuples()]
        path = out / "table_build_memory.md"
        path.write_text("\n".join(lines) + "\n")
        written.append(path)
        print(f"  wrote {path}")
    return written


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
    "fig_latency.png": fig_latency,
    "fig_scale.png": fig_scale,
    **FIGURES_ADAPTIVE,
}


def make_all(res: Path, out: Path | None = None) -> list[Path]:
    import matplotlib.pyplot as plt

    out = out or res
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in FIGURES.items():
        try:
            fig = fn(res)
        except Exception as e:  # one malformed CSV should not stop the other figures
            print(f"  FAILED {name}: {type(e).__name__}: {e}")
            continue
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
    make_tables(res)


if __name__ == "__main__":
    main()
