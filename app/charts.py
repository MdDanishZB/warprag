"""Plotly figures for the dashboard. Pure functions: tables in, go.Figure out (no GPU, no Gradio).

Colours follow bench/plot_style.py (one colour per method, everywhere); CPU methods are
dashed and FAISS uses square markers, as in the report figures.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.theme import ACCENT, GOOD, INK, LINE, MUTED, WARN
from bench.plot_style import METHOD_COLOR

FONT = "Inter, ui-sans-serif, system-ui, sans-serif"
T4_SMS = 40

PRETTY = {
    "warprag-fused": "WarpRAG fused",
    "warprag-twostep": "WarpRAG two-step",
    "warprag-twostep-cublas": "WarpRAG two-step + cuBLAS",
    "warprag-ivf": "WarpRAG IVF",
    "warprag-ivf-naive": "WarpRAG IVF",
    "warprag-ivf-chunked": "WarpRAG IVF (chunked)",
    "warprag-ivf-adaptive": "WarpRAG adaptive IVF (learned)",
    "warprag-ivf-naive+graph": "WarpRAG IVF + CUDA Graph",
    "warprag-fused+graph": "WarpRAG fused + CUDA Graph",
    "torch-flat-gpu": "PyTorch (GPU)",
    "faiss-flat-gpu": "FAISS Flat (GPU)",
    "faiss-ivf-gpu": "FAISS IVF (GPU)",
    "faiss-flat-cpu": "FAISS Flat (CPU)",
    "faiss-ivf-cpu": "FAISS IVF (CPU)",
    "numpy-flat-cpu": "NumPy (CPU)",
}


def pretty(m: str) -> str:
    return PRETTY.get(m, m)


def color(m: str) -> str:
    base = m.replace("+graph", "")
    if base == "warprag-ivf":
        base = "warprag-ivf-naive"
    return METHOD_COLOR.get(base, MUTED)


def dash(m: str) -> str:
    return "dash" if m.endswith("-cpu") or m.endswith("-cublas") else "solid"


def marker(m: str) -> str:
    return "square" if m.startswith("faiss") else "circle"


def is_ours(m: str) -> bool:
    return m.startswith("warprag")


# ---------------------------------------------------------------- shared look
def style(fig: go.Figure, title: str = "", height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, size=13, color=INK),
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16, color=INK)) if title else None,
        margin=dict(l=60, r=24, t=56 if title else 20, b=50), paper_bgcolor="white", plot_bgcolor="white",
        hoverlabel=dict(font=dict(family=FONT, size=13), bgcolor="white"),
        showlegend=legend,
        legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor=LINE, borderwidth=1, font=dict(size=12)),
    )
    fig.update_xaxes(gridcolor=LINE, linecolor=MUTED, zeroline=False, ticks="outside", tickcolor=LINE)
    fig.update_yaxes(gridcolor=LINE, linecolor=MUTED, zeroline=False, ticks="outside", tickcolor=LINE)
    return fig


def nice(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.0f}"
    return f"{v:g}"


def log_ticks(lo: float, hi: float) -> tuple[list, list]:
    """Plain-number tick values at 1-2-5 steps (decades only for very wide ranges)."""
    lo, hi = max(lo, 1e-9), max(hi, lo * 1.0001)
    span = math.log10(hi / lo)
    subs = (1,) if span > 3 else (1, 2, 5)
    vals = [m * 10 ** e for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
            for m in subs if lo / 1.05 <= m * 10 ** e <= hi * 1.05]
    return vals, [nice(v) for v in vals]


def log_axis(axis_update, values) -> dict:
    v = [x for x in values if x and x > 0 and x == x]
    if not v:
        return {"type": "log"}
    tv, tt = log_ticks(min(v), max(v))
    return {"type": "log", "tickvals": tv, "ticktext": tt}


def empty(msg: str, height: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=15, color=MUTED))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height=height, legend=False)


# ---------------------------------------------------------------- saved SIFT1M results
def qps_vs_batch(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for m, g in df.groupby("method", sort=False):
        g = g.sort_values("batch")
        fig.add_scatter(x=g["batch"], y=g["qps"], name=pretty(m), mode="lines+markers",
                        line=dict(color=color(m), width=3 if is_ours(m) else 2, dash=dash(m)),
                        marker=dict(symbol=marker(m), size=9),
                        customdata=np.c_[g["recall10"]],
                        hovertemplate=f"<b>{pretty(m)}</b><br>batch %{{x}}<br>%{{y:,.0f}} queries/s"
                                      "<br>recall@10 %{customdata[0]:.4f}<extra></extra>")
    b = sorted(df["batch"].unique())
    fig.update_xaxes(type="log", tickvals=b, ticktext=[str(int(x)) for x in b], title="queries per call (batch)")
    fig.update_yaxes(title="queries per second", **log_axis(None, df["qps"]))
    return style(fig, "Exact search on SIFT1M (1M vectors): throughput vs batch size", 460)


def latency_dumbbell(lat: pd.DataFrame) -> go.Figure:
    d = lat.sort_values("lat_p50_ms", ascending=True).reset_index(drop=True)
    names = [pretty(m) for m in d["method"]]
    fig = go.Figure()
    for i, r in d.iterrows():
        fig.add_scatter(x=[r["lat_p50_ms"], r["lat_p99_ms"]], y=[names[i]] * 2, mode="lines",
                        line=dict(color=color(r["method"]), width=3), showlegend=False, hoverinfo="skip")
    cols = [color(m) for m in d["method"]]
    fig.add_scatter(x=d["lat_p50_ms"], y=names, mode="markers+text", name="p50 (typical)",
                    marker=dict(size=13, color=cols), text=[f"{v:.2f} ms" for v in d["lat_p50_ms"]],
                    textposition="top center", textfont=dict(size=11, color=MUTED),
                    hovertemplate="<b>%{y}</b><br>p50 %{x:.3f} ms<extra></extra>")
    fig.add_scatter(x=d["lat_p99_ms"], y=names, mode="markers", name="p99 (tail)",
                    marker=dict(size=13, color="white", line=dict(color=cols, width=2.5)),
                    hovertemplate="<b>%{y}</b><br>p99 %{x:.3f} ms<extra></extra>")
    fig.update_xaxes(title="milliseconds per single-query call (log scale)",
                     **log_axis(None, list(d["lat_p50_ms"]) + list(d["lat_p99_ms"])))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0))
    return style(fig, "Single-query latency on SIFT1M (IVF at nprobe 16)", 80 + 44 * len(d))


def recall_qps(ivf: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for m, g in ivf.groupby("method", sort=False):
        b = g["batch"].max()
        g = g[g["batch"] == b].sort_values("nprobe")
        fig.add_scatter(x=g["recall10"], y=g["qps"], name=f"{pretty(m)} (batch {int(b)})",
                        mode="lines+markers", line=dict(color=color(m), width=3 if is_ours(m) else 2, dash=dash(m)),
                        marker=dict(symbol=marker(m), size=9), customdata=g["nprobe"],
                        hovertemplate=f"<b>{pretty(m)}</b><br>nprobe %{{customdata:.0f}}<br>recall@10 %{{x:.3f}}"
                                      "<br>%{y:,.0f} queries/s<extra></extra>")
    fig.update_xaxes(title="recall@10 (share of the true 10 nearest neighbours found)", range=[0.3, 1.02])
    fig.update_yaxes(title="queries per second", **log_axis(None, ivf["qps"]))
    fig.update_layout(legend=dict(x=0.01, y=0.02, yanchor="bottom"))
    return style(fig, "IVF on SIFT1M: speed vs accuracy (each point = one nprobe)", 460)


def roofline(rl: pd.DataFrame, peak_gbs: float = 320.0, peak_gflops: float = 8100.0) -> go.Figure:
    xs = np.logspace(-1, 3.7, 200)
    fig = go.Figure()
    fig.add_scatter(x=xs, y=np.minimum(peak_gflops, peak_gbs * xs), mode="lines", name="T4 roof",
                    line=dict(color=MUTED, width=2), hoverinfo="skip")
    fig.add_annotation(x=math.log10(1.2), y=math.log10(peak_gbs * 1.2 * 1.6), text="memory-bound: 320 GB/s",
                       showarrow=False, textangle=-38, font=dict(size=12, color=MUTED))
    fig.add_annotation(x=math.log10(600), y=math.log10(peak_gflops * 1.25), text="compute-bound: 8.1 TFLOP/s",
                       showarrow=False, font=dict(size=12, color=MUTED))
    for m, g in rl.groupby("method", sort=False):
        g = g.sort_values("batch")
        fig.add_scatter(x=g["ai"], y=g["gflops"], name=pretty(m), mode="lines+markers+text",
                        line=dict(color=color(m), width=3 if m == "warprag-fused" else 2, dash=dash(m)),
                        marker=dict(size=10), text=[f"B={int(b)}" if m == "warprag-fused" else "" for b in g["batch"]],
                        textposition="bottom right", textfont=dict(size=11, color=MUTED),
                        customdata=np.c_[g["batch"], g["model_gbs"]],
                        hovertemplate=f"<b>{pretty(m)}</b><br>batch %{{customdata[0]:.0f}}<br>"
                                      "%{x:.1f} FLOP/byte<br>%{y:,.0f} GFLOP/s<br>%{customdata[1]:.0f} GB/s<extra></extra>")
    fig.update_xaxes(title="arithmetic intensity (FLOP per byte of DRAM traffic)", **log_axis(None, [0.1, 4000]))
    fig.update_yaxes(title="achieved GFLOP/s", **log_axis(None, [30, 10000]))
    fig.update_layout(legend=dict(x=0.01, y=0.99))
    return style(fig, "Roofline: where each kernel sits on the T4", 460)


def cluster_sizes(cs: pd.DataFrame, faiss: pd.DataFrame | None = None) -> go.Figure:
    fig = go.Figure()
    series = [(f"WarpRAG IVF, {c} index", g["size"].to_numpy(), "warprag-ivf-naive", "solid" if c == "kmeans" else "dash")
              for c, g in cs.groupby("clustering", sort=False)]
    if faiss is not None:
        series.append(("FAISS IVF", faiss["size"].to_numpy(), "faiss-ivf-gpu", "solid"))
    for name, s, m, ds in series:
        s = np.sort(s)[::-1]
        fig.add_scatter(x=np.arange(1, len(s) + 1), y=s, name=f"{name} (max {s.max():,} = {s.max() / s.mean():.1f}× mean)",
                        mode="lines", line=dict(color=color(m), width=2.5, dash=ds),
                        hovertemplate="list rank %{x}<br>%{y:,} vectors<extra></extra>")
    mean = float(cs["size"].mean())
    fig.add_hline(y=mean, line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text=f"mean {mean:,.0f}", annotation_position="top right")
    fig.update_xaxes(title="list rank (largest first, log scale)", type="log")
    fig.update_yaxes(title="vectors in the list")
    return style(fig, "IVF list sizes: a few lists are much bigger than the rest", 380)


# ---------------------------------------------------------------- SM timelines
def _lanes(df: pd.DataFrame) -> pd.DataFrame:
    from instrument.timeline import assign_lanes

    return df if "lane" in df else assign_lanes(df)


def sm_busy_curve(df: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    """How many SMs are running at least one block at each time in t."""
    out = np.zeros(len(t), dtype=int)
    for _, g in df.groupby("smid"):
        s, e = g["start_us"].to_numpy(), g["end_us"].to_numpy()
        out += ((s[None, :] <= t[:, None]) & (e[None, :] > t[:, None])).any(axis=1)
    return out


def timeline_pair(naive: pd.DataFrame, chunked: pd.DataFrame, title: str, n_frames: int = 41,
                  sm_count: int = T4_SMS) -> go.Figure:
    """Two Gantt charts (naive, chunked) over a shared time axis, plus a 'SMs busy' curve.
    Bars are coloured by the work each block did. A slider moves a time cursor across all three."""
    from instrument.timeline import summary

    runs = {"naive": _lanes(naive), "chunked": _lanes(chunked)}
    span = max(d["end_us"].max() for d in runs.values())
    vmax = max(d["nvec"].max() for d in runs.values())
    stats = {k: summary(d, sm_count) for k, d in runs.items()}
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.38, 0.38, 0.24],
                        subplot_titles=[
                            f"<b>Naive scan</b>: one block per list · {stats['naive']['blocks']:,} blocks · "
                            f"done at {stats['naive']['span_us'] / 1e3:.2f} ms · biggest block "
                            f"{stats['naive']['nvec_max_over_mean']:.1f}× the average",
                            f"<b>Chunked scan</b>: lists cut into equal chunks · {stats['chunked']['blocks']:,} blocks · "
                            f"done at {stats['chunked']['span_us'] / 1e3:.2f} ms · biggest block "
                            f"{stats['chunked']['nvec_max_over_mean']:.1f}× the average",
                            "SMs with work over time (out of 40)"])
    for row, (mode, d) in enumerate(runs.items(), start=1):
        nl = int(d["lane"].max()) + 1
        y = d["smid"] + (d["lane"] + 0.5) / nl - 0.5
        fig.add_bar(x=d["dur_us"].clip(lower=0.5), base=d["start_us"], y=y, orientation="h", width=0.9 / nl,
                    marker=dict(color=d["nvec"], colorscale=[[0, "#cfe3f8"], [0.25, "#6aa6e6"], [1, "#0b2f63"]],
                                cmin=0, cmax=vmax, line=dict(width=0),
                                colorbar=dict(title=dict(text="vectors<br>per block", font=dict(size=11)),
                                              len=0.6, y=0.62, thickness=12) if row == 1 else None,
                                showscale=row == 1),
                    customdata=np.c_[d["smid"], d["nvec"], d["dur_us"]],
                    hovertemplate="SM %{customdata[0]}<br>%{customdata[1]:,} vectors<br>"
                                  "%{customdata[2]:.0f} µs<extra></extra>", showlegend=False, row=row, col=1)
        # tail as defined in instrument/timeline.summary (same number as the stat cards)
        st = stats[mode]
        end = float(d["end_us"].max())
        fig.add_vrect(x0=end - st["tail_us"], x1=end, fillcolor=WARN, opacity=0.12, line_width=0, row=row, col=1)
        fig.add_annotation(x=end, y=sm_count + 1.4, text=f"idle tail {100 * st['tail_frac']:.0f}%", xanchor="right",
                           showarrow=False, font=dict(size=11, color=WARN), row=row, col=1)
        fig.update_yaxes(title="SM id", range=[-1, sm_count + 2.5], showgrid=False, row=row, col=1)
    t = np.linspace(0, span, 240)
    fills = {"naive": "rgba(237,161,0,0.25)", "chunked": "rgba(27,175,122,0.25)"}
    for mode in ("chunked", "naive"):  # naive drawn last so its long tail stays visible
        busy = sm_busy_curve(runs[mode], t)
        fig.add_scatter(x=t, y=busy, mode="lines", name=f"{mode} scan: SMs busy", line=dict(
            color=color("warprag-ivf-naive" if mode == "naive" else "warprag-ivf-chunked"), width=2.5),
            fill="tozeroy", fillcolor=fills[mode],
            hovertemplate=f"{mode}: %{{y}} SMs busy at %{{x:.0f}} µs<extra></extra>", row=3, col=1)
    fig.update_yaxes(title="SMs busy", range=[0, sm_count + 3], row=3, col=1)
    fig.update_xaxes(title="time since the first block started (µs)", range=[0, span * 1.02], row=3, col=1)

    for a in fig.layout.annotations[:3]:  # subplot titles, left-aligned
        a.update(font=dict(size=13, color=INK), x=0, xanchor="left")

    # time cursor: a slider that moves a vertical line across all rows and counts busy SMs.
    # (Gradio's Plot component drops Plotly animation frames, so this uses relayout steps.)
    def cursor(x):
        busy = {m: int(sm_busy_curve(d, np.array([x]))[0]) for m, d in runs.items()}
        shapes = [dict(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1,
                       line=dict(color=INK, width=2))]
        ann = [dict(xref="paper", yref="paper", x=1, y=1.045, xanchor="right", yanchor="bottom", showarrow=False,
                    text=f"at {x / 1e3:.2f} ms · SMs busy: naive <b>{busy['naive']}</b>/{sm_count} · "
                         f"chunked <b>{busy['chunked']}</b>/{sm_count}", font=dict(size=13, color=INK))]
        return shapes, ann

    base_shapes = [sh.to_plotly_json() for sh in fig.layout.shapes]
    base_ann = [a.to_plotly_json() for a in fig.layout.annotations]
    steps = []
    for x in np.linspace(0, span, n_frames):
        sh, an = cursor(float(x))
        steps.append(dict(method="relayout", label=f"{x / 1e3:.1f}",
                          args=[{"shapes": base_shapes + sh, "annotations": base_ann + an}]))
    sh0, an0 = cursor(float(span) * 0.5)
    fig.update_layout(shapes=base_shapes + sh0, annotations=base_ann + an0,
                      sliders=[dict(active=n_frames // 2, steps=steps, x=0, len=1, y=-0.1, yanchor="top",
                                    pad=dict(t=0, b=0), currentvalue=dict(prefix="time cursor (ms): ",
                                                                          font=dict(size=12, color=INK)),
                                    font=dict(size=10, color=MUTED), ticklen=3)],
                      bargap=0, barmode="overlay")
    style(fig, title, 840, legend=True)
    top3 = fig.layout.yaxis3.domain[1]          # legend sits on the busy-curve title line, right side
    fig.update_layout(margin=dict(t=110, b=130), title=dict(y=0.985, yanchor="top"),
                      legend=dict(orientation="h", x=1, xanchor="right", y=top3 + 0.005, yanchor="bottom",
                                  bgcolor="rgba(0,0,0,0)", borderwidth=0))
    return fig


# ---------------------------------------------------------------- load-balancing simulator
def simulate_schedule(sizes: np.ndarray, chunk: int | None, sms: int = T4_SMS, overhead: float = 40.0):
    """Toy GPU block scheduler: blocks are handed out in order to whichever SM frees first.
    A block's time = its vectors + a fixed launch overhead. chunk=None: one block per list."""
    import heapq

    work = []
    for s in sizes:
        if chunk:
            work += [chunk] * (int(s) // chunk) + ([int(s) % chunk] if int(s) % chunk else [])
        else:
            work.append(int(s))
    heap = [(0.0, i) for i in range(sms)]
    blocks = []
    for w in work:
        t, sm = heapq.heappop(heap)
        dur = w + overhead
        blocks.append((sm, t, t + dur, w))
        heapq.heappush(heap, (t + dur, sm))
    df = pd.DataFrame(blocks, columns=["smid", "start_us", "end_us", "nvec"])
    df["dur_us"] = df["end_us"] - df["start_us"]
    df["lane"] = 0
    return df


def schedule_pair(sizes: np.ndarray, chunk: int, sms: int = T4_SMS) -> tuple[go.Figure, dict]:
    runs = {"one block per list": simulate_schedule(sizes, None, sms),
            f"chunks of {chunk}": simulate_schedule(sizes, chunk, sms)}
    ideal = float(np.sum(sizes)) / sms  # every SM busy until the same moment, no overhead
    span = max(d["end_us"].max() for d in runs.values())
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[f"<b>{k}</b>: {len(d):,} blocks, finishes at {d['end_us'].max():,.0f}"
                                        for k, d in runs.items()])
    out = {}
    for row, (k, d) in enumerate(runs.items(), start=1):
        fig.add_bar(x=d["dur_us"], base=d["start_us"], y=d["smid"], orientation="h", width=0.8,
                    marker=dict(color=d["nvec"], colorscale=[[0, "#cfe3f8"], [1, "#0b2f63"]],
                                cmin=0, cmax=max(sizes), line=dict(color="white", width=0.4)),
                    customdata=np.c_[d["smid"], d["nvec"]], showlegend=False,
                    hovertemplate="SM %{customdata[0]} · %{customdata[1]:,} vectors<extra></extra>", row=row, col=1)
        out[k] = {"finish": float(d["end_us"].max()), "busy": float(d["dur_us"].sum() / (sms * d["end_us"].max())),
                  "blocks": len(d)}
        fig.update_yaxes(title="SM", range=[-1, sms], showgrid=False, row=row, col=1)
    fig.add_vline(x=ideal, line=dict(color=GOOD, dash="dash", width=2))
    fig.add_annotation(x=ideal, y=0.97, yref="y domain", text="perfect balance", showarrow=False,
                       font=dict(color=GOOD, size=12), xanchor="left", yanchor="top", xshift=4,
                       bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(title="time (units of vectors scanned)", range=[0, span * 1.03], row=2, col=1)
    style(fig, "", 560, legend=False)
    for a in fig.layout.annotations[:2]:
        a.update(font=dict(size=13, color=INK), x=0, xanchor="left")
    return fig, out


# ---------------------------------------------------------------- live / replayed race
def race_bars(rows: list[dict], metric: str, total: int | None = None) -> go.Figure:
    """Horizontal race bars. metric 'qps' (higher wins) or 'lat_p50_ms' (lower wins).
    Each bar is labelled with its speed-up over the slowest finisher (normally the CPU)."""
    if not rows:
        return empty("Press a race button to start.", 380)
    d = pd.DataFrame(rows)
    higher = metric == "qps"
    d = d.sort_values(metric, ascending=not higher)
    worst = d[metric].min() if higher else d[metric].max()
    ref = d.loc[d[metric] == worst, "method"].iloc[0]
    speed = d[metric] / worst if higher else worst / d[metric]
    unit = "queries/s" if higher else "ms per query"
    text = [("baseline" if m == ref else f"{s:,.0f}× {pretty(ref)}" if higher else f"{s:,.0f}× faster")
            for m, s in zip(d["method"], speed)]
    text = [f"{v:,.0f} q/s · {t}" if higher else f"{v:.3f} ms · {t}" for v, t in zip(d[metric], text)]
    if "recall10" in d:
        text = [t + (f" · recall {r:.3f}" + (" ✓" if r >= 0.99 else "")) if r == r else t
                for t, r in zip(text, d["recall10"])]
    fig = go.Figure(go.Bar(
        x=d[metric], y=[pretty(m) for m in d["method"]], orientation="h", text=text, textposition="outside",
        cliponaxis=False, marker=dict(color=[color(m) for m in d["method"]],
                                      line=dict(color=[INK if is_ours(m) else "white" for m in d["method"]], width=1.5)),
        hovertemplate=f"<b>%{{y}}</b><br>%{{x:,.3f}} {unit}<extra></extra>"))
    vals = list(d[metric])
    lo, hi = min(vals) / 1.6, max(vals) * 60  # room on the right for the labels
    ax = log_axis(None, [lo, hi])
    fig.update_xaxes(title=f"{unit} (log scale){'' if higher else ', shorter is better'}",
                     range=[math.log10(lo), math.log10(hi)], **ax)
    fig.update_yaxes(autorange="reversed" if higher else True, showgrid=False)
    done = f" · {len(d)}/{total} finished" if total else ""
    style(fig, ("Throughput race: batch of queries" if higher else "Latency race: one query per call") + done,
          120 + 52 * max(len(d), 3), legend=False)
    fig.update_layout(margin=dict(r=40))
    return fig


def amdahl_bar(embed_ms: float, search_ms: float, generate_ms: float) -> go.Figure:
    parts = [("embed the question", embed_ms, "#94a3b8"), ("GPU vector search", search_ms, ACCENT),
             ("LLM writes the answer", generate_ms, "#e5e7eb")]
    total = sum(p[1] for p in parts) or 1.0
    fig = go.Figure()
    for name, v, c in parts:
        fig.add_bar(x=[v], y=[""], orientation="h", name=f"{name}: {v:,.1f} ms ({100 * v / total:.1f}%)",
                    marker=dict(color=c, line=dict(color="white", width=1)),
                    hovertemplate=f"{name}<br>%{{x:,.2f}} ms<extra></extra>")
    fig.add_annotation(x=embed_ms + search_ms / 2, y=0.42, ax=60, ay=-46, axref="pixel", ayref="pixel",
                       text=f"<b>GPU search: {search_ms:.2f} ms</b> ({100 * search_ms / total:.1f}% of the time)",
                       showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=ACCENT, xanchor="left",
                       font=dict(size=13, color=ACCENT), bgcolor="white")
    fig.update_xaxes(range=[0, total * 1.01], ticksuffix=" ms")
    fig.update_yaxes(visible=False)
    style(fig, "Where the time goes (Amdahl's law)", 240)
    fig.update_layout(barmode="stack", bargap=0.3, margin=dict(t=60, b=70),
                      legend=dict(orientation="h", y=-0.32, x=0, yanchor="top", traceorder="normal",
                                  borderwidth=0, bgcolor="rgba(0,0,0,0)"))
    return fig


def engine_compare(rows: list[dict]) -> go.Figure:
    if not rows:
        return empty("Ask a question, then compare engines.", 260)
    d = pd.DataFrame(rows).sort_values("search_ms")
    fig = go.Figure(go.Bar(x=d["search_ms"], y=[pretty(m) for m in d["method"]], orientation="h",
                           text=[f"{v:.2f} ms" for v in d["search_ms"]], textposition="outside", cliponaxis=False,
                           marker=dict(color=[color(m) for m in d["method"]])))
    fig.update_xaxes(title="search time for this question (ms)", range=[0, d["search_ms"].max() * 1.3])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return style(fig, "Same question, every engine", 90 + 46 * len(d), legend=False)


# ---------------------------------------------------------------- quality slider
def recall_gauge(recall: float, nprobe: int, k: int = 5) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * recall, number=dict(suffix="%", font=dict(size=40)),
        title=dict(text=f"this question: share of the exact top-{k} found · nprobe {nprobe}", font=dict(size=14)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ACCENT),
                   steps=[dict(range=[0, 80], color="#fde8e1"), dict(range=[80, 95], color="#fdf4dc"),
                          dict(range=[95, 100], color="#e3f5ec")])))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10), font=dict(family=FONT))
    return fig


def recall_curve(curve: pd.DataFrame, nprobe: int | None = None) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=curve["nprobe"], y=curve["recall10"], name="recall@10", mode="lines+markers",
                    line=dict(color=GOOD, width=3), marker=dict(size=9),
                    hovertemplate="nprobe %{x}<br>recall@10 %{y:.3f}<extra></extra>", secondary_y=False)
    fig.add_scatter(x=curve["nprobe"], y=curve["search_ms"], name="search time", mode="lines+markers",
                    line=dict(color=ACCENT, width=2, dash="dot"), marker=dict(size=7),
                    hovertemplate="nprobe %{x}<br>%{y:.3f} ms per query<extra></extra>", secondary_y=True)
    if nprobe is not None and nprobe in set(curve["nprobe"]):
        r = curve[curve["nprobe"] == nprobe].iloc[0]
        fig.add_scatter(x=[nprobe], y=[r["recall10"]], mode="markers", name="you are here",
                        marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=INK, width=3)),
                        hoverinfo="skip", secondary_y=False)
    p = sorted(curve["nprobe"].unique())
    fig.update_xaxes(type="log", tickvals=p, ticktext=[str(int(x)) for x in p], title="nprobe (lists searched per query)")
    fig.update_yaxes(title="recall@10", range=[0, 1.04], secondary_y=False)
    fig.update_yaxes(title="ms per query", secondary_y=True, showgrid=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.3, x=0))
    n = int(curve["n_queries"].iloc[0]) if "n_queries" in curve else None
    return style(fig, f"Over {n} random queries: more lists searched = higher recall, more time" if n else
                 "Recall vs nprobe", 330)


# ---------------------------------------------------------------- scale
SCALE_METRICS = {  # label -> (column, log y axis, short axis title)
    "Single-query latency (ms, lower is better)": ("lat_p50_ms", True, "ms per query (log)"),
    "Throughput at batch 256 (queries/s)": ("qps_b256", True, "queries per second (log)"),
    "Index build time (s)": ("build_s", False, "seconds"),
    "Index memory (GB)": ("expected_gb", False, "GB on the GPU"),
}


def scale_chart(sc: pd.DataFrame, metric_label: str) -> go.Figure:
    col, logy, ytitle = SCALE_METRICS[metric_label]
    d = sc[~sc["skipped"].astype(bool)].copy()
    title = f"{metric_label.split(' (')[0]} vs database size (synthetic 128-d vectors)"
    if col == "expected_gb":
        return _memory_bars(d, title)
    fig = go.Figure()
    for m, g in d.groupby("method", sort=False):
        g = g.sort_values("n")
        fig.add_scatter(x=g["n"] / 1e6, y=g[col], name=pretty(m), mode="lines+markers+text",
                        line=dict(color=color(m), width=3), marker=dict(size=11),
                        text=[nice(v) if v >= 10 else f"{v:.2f}" for v in g[col]], textposition="top center",
                        textfont=dict(size=11, color=MUTED),
                        hovertemplate=f"<b>{pretty(m)}</b><br>%{{x:g}}M vectors<br>%{{y:,.3f}}<extra></extra>")
    n = sorted(d["n"].unique() / 1e6)
    fig.update_xaxes(type="log", tickvals=n, ticktext=[f"{x:g}M" for x in n], title="database size (vectors)")
    fig.update_yaxes(title=ytitle, **(log_axis(None, d[col]) if logy else {}))
    fig.update_layout(legend=dict(x=0.01, y=0.99))
    return style(fig, title, 430)


def _memory_bars(d: pd.DataFrame, title: str) -> go.Figure:
    """Exact engines share one index layout, so memory is one bar for exact and one for IVF per size."""
    if "expected_gb" not in d:
        from app.results import expected_index_gb
        dim = d["dim"] if "dim" in d else [128] * len(d)
        d = d.assign(expected_gb=[expected_index_gb(n, k, m) for n, k, m in zip(d["n"], dim, d["method"])])
    fig = go.Figure()
    groups = [("exact search (fused / two-step)", d[~d["method"].astype(str).str.contains("ivf")],
               color("warprag-fused")),
              ("IVF (adds list ids)", d[d["method"].astype(str).str.contains("ivf")], color("warprag-ivf"))]
    for name, g, c in groups:
        if g.empty:
            continue
        g = g.groupby("n", as_index=False)["expected_gb"].max().sort_values("n")
        fig.add_bar(x=[f"{n / 1e6:g}M" for n in g["n"]], y=g["expected_gb"], name=name, marker_color=c,
                    text=[f"{v:.2f} GB" for v in g["expected_gb"]], textposition="outside",
                    textfont=dict(size=11, color=INK),
                    hovertemplate=f"<b>{name}</b><br>%{{x}} vectors<br>%{{y:.2f}} GB<extra></extra>")
    fig.add_hline(y=16, line=dict(color=WARN, dash="dash"), annotation_text="T4 memory: 16 GB",
                  annotation_position="top right", annotation_font=dict(color=WARN))
    fig.update_xaxes(title="database size (vectors)")
    fig.update_yaxes(title="GB on the GPU", range=[0, 17.5])
    fig.update_layout(barmode="group", bargap=0.35, legend=dict(x=0.01, y=0.92))
    return style(fig, title, 430)


# ---------------------------------------------------------------- Contribution C: adaptive IVF
ADAPTIVE_LINES = {  # policy -> (legend name, colour method, dash, marker)
    "plain": ("fixed nprobe (normal IVF)", "warprag-ivf-chunked", "solid", "circle"),
    "fixed": ("fixed budget, two rounds", "warprag-ivf-chunked", "dot", "circle-open"),
    "ratio": ("distance-ratio rule (no ML)", None, "dash", "triangle-up"),
    "gain": ("learned per-query budget (ours)", "warprag-ivf-adaptive", "solid", "circle"),
}
STAGES = [("coarse_ms", "find candidate lists"), ("round1_ms", "round 1: 2 lists"),
          ("policy_ms", "model decides the budget"), ("round2_ms", "round 2: the rest"), ("merge_ms", "merge")]
STAGE_COLORS = ["#9db8d9", "#5b8fc7", "#c2410c", "#0e7490", "#b9b8b0"]


def _param_text(policy: str, p) -> str:
    return {"plain": f"nprobe {p:g}", "fixed": f"{p:g} lists", "ratio": f"τ {p:.3g}", "gain": f"λ {p:.2g}"}[policy]


def adaptive_recall_qps(a, batch: int, highlight: float | None = None, band=None) -> go.Figure:
    """Recall vs throughput for every policy (+ FAISS), optional highlighted λ and winning recall band."""
    fig = go.Figure()
    if band:
        fig.add_vrect(x0=band[0], x1=band[1], fillcolor=GOOD, opacity=0.07, line_width=0,
                      annotation_text="learned policy fastest", annotation_position="top left",
                      annotation_font=dict(size=11, color=GOOD))
    for pol, (name, meth, dsh, mk) in ADAPTIVE_LINES.items():
        g = a.at(batch, pol)
        if g.empty:
            continue
        col = color(meth) if meth else MUTED
        fig.add_scatter(x=g["recall10"], y=g["qps"], name=name, mode="lines+markers",
                        line=dict(color=col, width=3.5 if pol == "gain" else 2, dash=dsh),
                        marker=dict(symbol=mk, size=8 if pol == "gain" else 6),
                        customdata=np.c_[[_param_text(pol, p) for p in g["param"]], g["avg_lists"], g["avg_vectors"]],
                        hovertemplate=f"<b>{name}</b><br>%{{customdata[0]}}<br>recall@10 %{{x:.3f}}<br>"
                                      "%{y:,.0f} queries/s<br>%{customdata[1]:.1f} lists, %{customdata[2]:,.0f} vectors"
                                      " per query<extra></extra>")
    if a.faiss is not None:
        f = a.faiss[a.faiss["batch"] == batch].sort_values("recall10")
        if len(f):
            fig.add_scatter(x=f["recall10"], y=f["qps"], name="FAISS IVF (GPU)", mode="lines+markers",
                            line=dict(color=color("faiss-ivf-gpu"), width=2), marker=dict(symbol="square", size=8),
                            customdata=f["nprobe"], hovertemplate="<b>FAISS IVF</b><br>nprobe %{customdata:.0f}<br>"
                            "recall@10 %{x:.3f}<br>%{y:,.0f} queries/s<extra></extra>")
    if highlight is not None:
        g = a.at(batch, "gain")
        r = g.loc[(g["param"] - highlight).abs().idxmin()]
        fig.add_scatter(x=[r["recall10"]], y=[r["qps"]], mode="markers", name="selected λ", showlegend=False,
                        marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                        hoverinfo="skip")
    lo = max(0.5, a.sweep["recall10"].min() - 0.02)
    fig.update_xaxes(title="recall@10 (share of the true 10 nearest neighbours found)", range=[lo, 1.0])
    fig.update_yaxes(title="queries per second", **log_axis(None, a.sweep.loc[a.sweep["batch"] == batch, "qps"]))
    fig.update_layout(legend=dict(x=0.01, y=0.02, yanchor="bottom"))
    return style(fig, f"Speed vs accuracy, batches of {batch:,} queries (up and right is better)", 480)


def adaptive_recall_cost(a) -> go.Figure:
    """Recall vs vectors scanned per query: the work each policy needs (left is better)."""
    fig = go.Figure()
    d = a.sweep[a.sweep["batch"] == a.big]
    for pol in ("plain", "ratio", "gain"):
        name, meth, dsh, mk = ADAPTIVE_LINES[pol]
        g = d[d["policy"] == pol].sort_values("avg_vectors")
        fig.add_scatter(x=g["avg_vectors"], y=g["recall10"], name=name, mode="lines+markers",
                        line=dict(color=color(meth) if meth else MUTED, width=3.5 if pol == "gain" else 2, dash=dsh),
                        marker=dict(symbol=mk, size=7),
                        hovertemplate=f"<b>{name}</b><br>%{{x:,.0f}} vectors per query<br>recall@10 %{{y:.3f}}"
                                      "<extra></extra>")
    fig.update_xaxes(title="vectors scanned per query (mean)", **log_axis(None, d["avg_vectors"]))
    fig.update_yaxes(title="recall@10", range=[max(0.5, d["recall10"].min() - 0.02), 1.0])
    fig.update_layout(legend=dict(x=0.99, xanchor="right", y=0.02, yanchor="bottom"))
    return style(fig, "Work needed for each recall (left is better)", 420)


def adaptive_lists_hist(a, plain_nprobe: int | None = None, recall: float | None = None) -> go.Figure:
    """How many lists each test query got from the learned policy, vs the one fixed nprobe for the same recall."""
    q = a.per_query
    if q is None:
        return empty("adaptive_lists_per_query.csv missing")
    fig = go.Figure()
    fig.add_histogram(x=q["lists"], xbins=dict(start=0.5, end=q["lists"].max() + 0.5, size=1),
                      marker=dict(color=color("warprag-ivf-adaptive"), line=dict(width=0)), opacity=0.9,
                      name=f"learned: mean {q['lists'].mean():.1f} lists",
                      hovertemplate="%{x} lists: %{y} queries<extra></extra>")
    if plain_nprobe:
        fig.add_vline(x=plain_nprobe, line=dict(color=color("warprag-ivf-chunked"), width=3, dash="dash"),
                      annotation_text=f"normal IVF: every query scans {plain_nprobe}",
                      annotation_position="top right", annotation_font=dict(size=12, color=INK))
    fig.update_xaxes(title="lists scanned for one query")
    fig.update_yaxes(title="test queries")
    t = f" (recall {recall:.3f})" if recall else ""
    fig.update_layout(legend=dict(x=0.99, xanchor="right", y=0.7), bargap=0.05)
    return style(fig, f"Lists per question chosen by the model{t}", 380)


def adaptive_stages(profile: pd.DataFrame) -> go.Figure:
    """Where the time goes, per batch size: one stacked bar per engine variant."""
    names = {"fixed16": "two rounds, fixed 16 lists", "gain-unfused": "learned (model in CuPy)",
             "gain": "learned (fused policy kernel)"}
    batches = sorted(profile["batch"].unique())
    fig = make_subplots(rows=1, cols=len(batches), subplot_titles=[f"batch {b:,}" for b in batches],
                        horizontal_spacing=0.09)
    for j, b in enumerate(batches, start=1):
        d = profile[profile["batch"] == b].set_index("policy").reindex([p for p in names if p in set(profile["policy"])])
        for (col, label), c in zip(STAGES, STAGE_COLORS):
            fig.add_bar(y=[names[p] for p in d.index], x=d[col], orientation="h", name=label, marker_color=c,
                        legendgroup=label, showlegend=j == 1,
                        hovertemplate=f"{label}: %{{x:.2f}} ms<extra>%{{y}}</extra>", row=1, col=j)
        fig.update_xaxes(title="ms per call", row=1, col=j)
        fig.update_yaxes(showticklabels=j == 1, autorange="reversed", row=1, col=j)
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.28, x=0))
    for an in fig.layout.annotations:
        an.update(font=dict(size=13, color=INK))
    return style(fig, "Where the time goes in one search call", 360)


# ---------------------------------------------------------------- live adaptive search explorer
def adaptive_explain(x: dict) -> go.Figure:
    """One question's adaptive decision (dict from app.explain.build): the 64 nearest groups in rank order,
    the model's predicted neighbours per group (bars: chosen / skipped), the true neighbours from exact
    search (markers), the budget, the oracle and normal IVF's nprobe, and the cost rule's score (right axis)."""
    P, p1, m = x["P"], x["p1"], x["m_kernel"]
    ranks = np.arange(1, P + 1)
    ours, plain = color("warprag-ivf-adaptive"), color("warprag-ivf-chunked")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_vrect(x0=0.5, x1=p1 + 0.5, fillcolor=LINE, opacity=0.6, line_width=0, layer="below",
                  annotation_text="round 1", annotation_position="top left", annotation_font=dict(size=11, color=MUTED))
    pr = np.array([np.nan if v is None else v for v in x["pred"]], dtype=float)
    chosen = (ranks > p1) & (ranks <= m)
    skipped = ranks > m
    for mask, name, c in ((chosen, "predicted neighbours · scanned", ours),
                          (skipped, "predicted neighbours · skipped", "#C9CED6")):
        fig.add_bar(x=ranks[mask], y=pr[mask], name=name, marker=dict(color=c, line=dict(width=0)),
                    customdata=np.array(x["sizes"])[mask],
                    hovertemplate="group #%{x}: model predicts %{y:.2f} neighbours · %{customdata:,} vectors"
                                  "<extra></extra>", secondary_y=False)
    tr = np.array(x["true"], dtype=float)
    hit = tr > 0
    fig.add_scatter(x=ranks[hit], y=tr[hit], mode="markers", name="true neighbours (exact search)",
                    marker=dict(symbol="diamond", size=11, color=INK, line=dict(color="white", width=1)),
                    hovertemplate="group #%{x}: holds %{y:.0f} of the exact top-10<extra></extra>", secondary_y=False)
    t = np.arange(len(x["score"]))
    sc = np.array(x["score"])
    fig.add_scatter(x=p1 + t + 0.5, y=sc, mode="lines", name="cost rule: predicted − λ × vectors",
                    line=dict(color=ACCENT, width=2, dash="dot"),
                    hovertemplate="scan %{customdata} groups: score %{y:.2f}<extra></extra>",
                    customdata=p1 + t, secondary_y=True)
    best = int(np.argmax(sc))
    fig.add_scatter(x=[p1 + best + 0.5], y=[sc[best]], mode="markers", showlegend=False,
                    marker=dict(color=ACCENT, size=10), hoverinfo="skip", secondary_y=True)
    lines = [(m, f"model's budget: {m}", ours, "solid"),
             (x["m_oracle"], f"exact-search oracle: {x['m_oracle']}{'+' if x['oracle_beyond'] else ''}", INK, "dash"),
             (x["plain_nprobe"], f"normal IVF: {x['plain_nprobe']}", plain, "dash")]
    ymax = float(np.nanmax(np.concatenate([np.nan_to_num(pr, nan=0.0), tr, [1.0]])))
    for i, (pos, label, c, d) in enumerate(lines):
        fig.add_vline(x=pos + 0.5, line=dict(color=c, width=2.5, dash=d))
        fig.add_annotation(x=pos + 0.5, y=ymax * (1.18 - 0.11 * i), text=label, showarrow=False, xanchor="left",
                           xshift=4, font=dict(size=12, color=c), bgcolor="rgba(255,255,255,0.85)", yref="y")
    fig.update_xaxes(title="the 64 nearest groups, nearest first (rank)", range=[0.4, P + 0.6], dtick=4)
    fig.update_yaxes(title="neighbours in the group", range=[0, ymax * 1.28], secondary_y=False)
    fig.update_yaxes(title="cost-rule score", showgrid=False, secondary_y=True)
    fig.update_layout(barmode="overlay", bargap=0.15, legend=dict(orientation="h", y=-0.22, x=0))
    return style(fig, f"Which groups were worth scanning? (λ = {x['lam']:.2g})", 460)


# ---------------------------------------------------------------- many users: the measured router
def router_chart(router, batch: int | None = None, used: str | None = None, live: dict | None = None,
                 replayed: bool = False) -> go.Figure:
    """Measured q/s vs questions per batch for normal and adaptive IVF (app.router.Router), the range where
    the router picks adaptive IVF shaded, and (optionally) this run's batch size and live measurement."""
    from app.router import LABEL
    names = {"plain": "warprag-ivf-chunked", "adaptive": "warprag-ivf-adaptive"}
    fig = go.Figure()
    co = router.crossover()
    bmax = max(router.batches)
    lg = math.log10  # on a log axis, the axis range and annotations take log10 units; shapes take data values
    if co is not None:
        fig.add_vrect(x0=co / 1.3, x1=bmax * 1.3, fillcolor=color("warprag-ivf-adaptive"), opacity=0.08,
                      line_width=0, layer="below")
        fig.add_annotation(x=lg(co / 1.3), y=1, yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                           text=f"router picks adaptive IVF (≥ {co:,} questions)", font=dict(size=12, color=INK))
    for e in ("plain", "adaptive"):
        g = router.df[router.df["engine"] == e]
        if g.empty:
            continue
        p = router.param.get(e)
        ptxt = f"nprobe {int(p)}" if e == "plain" and p == p else f"λ {float(p):.2g}" if p == p else ""
        fig.add_scatter(x=g["batch"], y=g["qps"], mode="lines+markers", name=f"{LABEL[e]} ({ptxt}, recall "
                        f"{router.recall[e]:.3f})", line=dict(color=color(names[e]), width=3),
                        marker=dict(size=8), customdata=g[["lat_p50_ms", "lat_p99_ms"]].to_numpy(),
                        hovertemplate="%{x:,} questions: %{y:,.0f} q/s · p50 %{customdata[0]:.2f} ms · "
                                      "p99 %{customdata[1]:.2f} ms<extra></extra>")
    if batch:
        fig.add_vline(x=batch, line=dict(color=INK, width=2, dash="dot"))
    if live:
        for e, v in live.items():
            fig.add_scatter(x=[batch], y=[v["qps"]], mode="markers", showlegend=e == used,
                            name=("this batch size (saved)" if replayed else "this run (live)") if e == used else None,
                            marker=dict(symbol="star" if e == used else "circle-open", size=18 if e == used else 13,
                                        color=color(names[e]), line=dict(color=INK, width=1.5)),
                            hovertemplate=f"this run, {LABEL[e]}: %{{y:,.0f}} q/s<extra></extra>")
    vals = router.df["batch"].to_numpy(float)
    fig.update_xaxes(title="questions arriving together (batch size)", range=[lg(min(vals) / 1.3), lg(bmax * 1.3)],
                     **log_axis({}, vals))
    fig.update_yaxes(type="log", title="questions per second")
    fig.update_layout(legend=dict(x=0.01, y=0.99, xanchor="left"))
    return style(fig, "Which engine is faster depends on how many questions arrive together", 420)
