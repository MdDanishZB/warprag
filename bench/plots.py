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

FLAT_CSVS = ("baselines.csv", "brute_batch.csv")
IVF_CSVS = ("baselines.csv", "ivf_sweep.csv")


def _read(res: Path, names) -> pd.DataFrame | None:
    frames = [pd.read_csv(res / n) for n in names if (res / n).is_file()]
    return pd.concat(frames, ignore_index=True) if frames else None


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


FIGURES = {
    "fig_qps_vs_batch.png": fig_qps_vs_batch,
    "fig_recall_qps.png": fig_recall_qps,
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
