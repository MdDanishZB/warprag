"""WarpRAG Performance Lab: the Phase 6 dashboard (Gradio + Plotly).

    python -m app.dashboard --share            # live on a GPU (Kaggle T4), public link
    python -m app.dashboard --share --no-llm   # live, retrieval only (saves GPU memory)
    python -m app.dashboard --offline          # no GPU: saved results + results/demo snapshot

Seven tabs in presentation order: Overview, Ask WarpRAG, Benchmark race, Inside the GPU,
Speed vs accuracy, Scale, Under the hood. Every chart can be drawn from saved files, so the
offline mode is a complete backup for presentation day.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app import charts as C  # noqa: E402
from app import diagrams as G  # noqa: E402
from app import theme as T  # noqa: E402
from app.results import Saved, expected_index_gb  # noqa: E402

NPROBE_CHOICES = ["1", "2", "4", "8", "16", "32", "64"]


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------- tab 0: overview
def overview_cards(h: dict) -> str:
    items = []
    if "fused_speedup_b1" in h:
        items.append(T.stat_card(f"{h['fused_speedup_b1']:.2f}×", "faster single-query exact search: our <b>fused "
                                 "distance + top-k</b> kernel vs our two-step kernel", "SIFT1M · 1M vectors · T4",
                                 C.color("warprag-fused")))
    if "ivf_graph_p50" in h:
        gain = 1 - h["ivf_graph_p50"] / h["faiss_ivf_p50"]
        items.append(T.stat_card(f"{h['ivf_graph_p50']:.2f}", f"per query with our <b>IVF + CUDA Graph</b>: "
                                 f"{_pct(gain)} faster than FAISS ({h['faiss_ivf_p50']:.2f} ms)",
                                 "SIFT1M · nprobe 16 · p50", C.color("warprag-ivf-naive"), "ms"))
    if "sm_busy_chunked" in h:
        items.append(T.stat_card(f"{_pct(h['sm_busy_naive'])} → {_pct(h['sm_busy_chunked'])}",
                                 "of the GPU's 40 SMs kept busy by our <b>load-balanced chunked scan</b> "
                                 "(skewed index)", "measured with per-block SM timestamps",
                                 C.color("warprag-ivf-chunked")))
    if "ours_vs_cpu" in h:
        items.append(T.stat_card(f"{h['ours_vs_cpu']:.0f}×", f"more queries/s than the best CPU exact search "
                                 f"(FAISS, 4 cores) — our own kernel, no libraries", "SIFT1M · batch 4096",
                                 C.color("faiss-flat-cpu")))
    if "recall_gap" in h:
        items.append(T.stat_card(f"±{h['recall_gap']:.3f}", f"recall difference vs FAISS IVF at every nprobe; "
                                 f"{h.get('ivf_vs_faiss_qps', 0):.2f}× its throughput", "same nlist, same training set",
                                 C.color("faiss-ivf-gpu")))
    if "scale_gap" in h:
        items.append(T.stat_card(f"{h['scale_gap']:.0f}×", f"faster with IVF than exact search at "
                                 f"{h['scale_n'] / 1e6:.0f}M vectors — the gap grows with the data",
                                 "synthetic 128-d · batch 1", T.ACCENT))
    return T.cards(items, cols=3) if items else T.note("No saved results found in results/sift1m.")


def pipeline_strip(p: dict | None) -> str:
    if not p:
        return T.pipeline([("question", "?"), ("embed", "–"), ("GPU vector search", "–"), ("LLM answer", "–")], hot=2)
    n = p.get("n_passages", 0)
    return (T.pipeline([("question", "1 sentence"), ("embed (MiniLM)", T.fmt_ms(p["embed_ms"])),
                        (f"GPU search · {n:,} passages", T.fmt_ms(p["search_ms"])),
                        ("LLM answer (Qwen 0.5B)", T.fmt_ms(p["generate_ms"]) if p.get("generate_ms") else "off")],
                       hot=2))


GUIDE = """<ol class="wr-guide">
<li><b>Ask WarpRAG</b>: a real question answered from Wikipedia; watch how small the search slice is.</li>
<li><b>Benchmark race</b>: CPU vs PyTorch vs FAISS vs our CUDA kernels on the same data, live.</li>
<li><b>Inside the GPU</b>: which SM ran which block, and when: why load balancing matters.</li>
<li><b>Speed vs accuracy</b>: turn one knob (nprobe) and see recall, time and the answer change.</li>
<li><b>Scale</b>: 1M → 10M vectors.</li>
<li><b>Under the hood</b>: how the kernels work, step by step, and which syllabus unit each uses.</li>
</ol>"""


# ---------------------------------------------------------------- app
def build_app(lab, saved: Saved):
    import gradio as gr

    h = saved.headlines()
    G.set_measured(h.get("fused_speedup_b1"))
    live = bool(getattr(lab, "live", False))
    detail = lab.label() if lab is not None else saved.run_label()
    has_lab = lab is not None and (live or lab.available())
    sc = saved.table("scale.csv")
    if sc is not None:
        sc["expected_gb"] = [expected_index_gb(n, 128, m) for n, m in zip(sc["n"], sc["method"])]
    cs = saved.table("cluster_sizes_balance.csv")

    with gr.Blocks(title="WarpRAG Performance Lab") as demo:
        gr.HTML(T.header(live, detail))

        # ============================================================ 0 overview
        with gr.Tab("Overview"):
            gr.HTML(T.caption("<b>WarpRAG</b> finds the passages an AI assistant needs to answer a question. "
                              "We wrote the search engine from scratch in CUDA and measured it against the "
                              "industry standards (FAISS, PyTorch) on a Tesla T4."))
            gr.HTML(pipeline_strip(h.get("pipeline")))
            gr.HTML(overview_cards(h))
            gr.HTML('<h3 style="margin:14px 0 4px">How to read this dashboard</h3>' + GUIDE)
            gr.HTML(T.takeaway("Search over 100,000 passages takes about a millisecond on the GPU; the "
                               "tabs show where that speed comes from and what it costs."))

        # ============================================================ 1 ask
        with gr.Tab("Ask WarpRAG"):
            gr.HTML(T.caption("Ask a question. The GPU searches every Wikipedia passage for the closest "
                              "meaning, then a small language model writes an answer from the top passages."))
            if not has_lab:
                gr.HTML(T.note("Needs the RAG corpus and a GPU (live), or a saved snapshot "
                               "(<code>python -m app.snapshot</code>) for offline mode."))
            else:
                qs = lab.chat_questions() if not live else lab.questions()
                engines = lab.engines()
                with gr.Row():
                    question = gr.Dropdown(qs, value=qs[0] if qs else None, allow_custom_value=live,
                                           label="Question" + ("" if live else " (offline: saved questions)"),
                                           scale=5)
                    engine = gr.Radio([(C.pretty(e), e) for e in engines], value=engines[0] if engines else None,
                                      label="Search engine", scale=4)
                with gr.Row():
                    k = gr.Slider(1, 10, value=5, step=1, label="passages to retrieve", scale=2)
                    gen = gr.Checkbox(value=True, label="generate an answer", scale=1)
                    ask = gr.Button("Ask", variant="primary", scale=1)
                    cmp_btn = gr.Button("Compare all engines on this question", scale=2)
                big = gr.HTML()
                answer = gr.HTML()
                amdahl = gr.Plot(show_label=False)
                cmp_plot = gr.Plot(show_label=False, visible=False)
                passages = gr.HTML()

                def on_ask(q, eng, kk, g):
                    if not q:
                        return "", T.note("Pick or type a question."), None, ""
                    try:
                        r = lab.ask(q, eng, int(kk), bool(g))
                    except KeyError as e:
                        return "", T.note(str(e)), None, ""
                    head = (f'<div class="wr-big">Searched <b>{r["n_passages"]:,}</b> passages in '
                            f'<b>{T.fmt_ms(r["search_ms"])}</b> with {C.pretty(eng)}</div>')
                    return (head, T.answer_html(q, r["answer"]),
                            C.amdahl_bar(r["embed_ms"], r["search_ms"], r["generate_ms"]),
                            T.passages_html(r["passages"]))

                def on_cmp(q):
                    rows = lab.compare(q) if q else []
                    return gr.update(value=C.engine_compare(rows), visible=True)

                ask.click(on_ask, [question, engine, k, gen], [big, answer, amdahl, passages])
                cmp_btn.click(on_cmp, [question], [cmp_plot])
                demo.load(on_ask, [question, engine, k, gen], [big, answer, amdahl, passages])
            gr.HTML(T.takeaway("The vector search is a tiny slice of the total time; the language model "
                               "dominates. That is Amdahl's law: the faster search matters most when the "
                               "database grows to millions of passages or many users ask at once."))

        # ============================================================ 2 race
        with gr.Tab("Benchmark race"):
            gr.HTML(T.caption("Every engine answers the <b>same queries</b> on the same data. "
                              "Bars appear as each engine finishes; the label says how many times faster it is "
                              "than the slowest (the CPU) and its recall (✓ = finds ≥ 99% of the true neighbours)."))
            if has_lab:
                with gr.Row():
                    b_thr = gr.Button("🏁 Throughput race (batches of 256 queries)", variant="primary")
                    b_lat = gr.Button("⏱ Latency race (one query at a time)")
                status = gr.Markdown()
                race_plot = gr.Plot(C.race_bars([], "qps"), show_label=False)

                def run_race(kind):
                    metric = "qps" if kind == "throughput" else "lat_p50_ms"
                    for rows, msg, total in lab.race(kind):
                        yield msg, C.race_bars(rows, metric, total)

                def race_throughput():
                    yield from run_race("throughput")

                def race_latency():
                    yield from run_race("latency")

                b_thr.click(race_throughput, None, [status, race_plot])
                b_lat.click(race_latency, None, [status, race_plot])
            else:
                gr.HTML(T.note("Live race needs a GPU or a saved snapshot; the full SIFT1M results are below."))
            gr.HTML('<h3 style="margin:16px 0 4px">Full benchmark on SIFT1M (1M vectors, saved run)</h3>')
            with gr.Tabs():
                with gr.Tab("Throughput vs batch"):
                    f = saved.flat()
                    gr.Plot(C.qps_vs_batch(f) if f is not None else C.empty("no data"), show_label=False)
                with gr.Tab("Single-query latency"):
                    lat = saved.table("latency.csv")
                    gr.Plot(C.latency_dumbbell(lat) if lat is not None else C.empty("no data"), show_label=False)
                with gr.Tab("Speed vs recall (IVF)"):
                    ivf = saved.ivf()
                    gr.Plot(C.recall_qps(ivf) if ivf is not None else C.empty("no data"), show_label=False)
            gr.HTML(T.takeaway("The GPU is orders of magnitude faster than the CPU. Our fused kernel wins "
                               "for single queries; for big batches the library GEMMs (cuBLAS, FAISS) are "
                               "faster, and our IVF reaches ~0.85× of FAISS with the same recall."))

        # ============================================================ 3 inside the GPU
        with gr.Tab("Inside the GPU"):
            gr.HTML(T.caption("An IVF search scans a few lists per query, one GPU <b>block</b> per list. Lists "
                              "have very different sizes, so some blocks run much longer and most SMs sit idle "
                              "waiting for them. Our <b>chunked scan</b> cuts lists into equal pieces."))
            gr.HTML(G.chunking_idea())
            with gr.Row():
                sources = ["Saved: SIFT1M (1M vectors)"] + (["Live: Wikipedia corpus"] if has_lab else [])
                src = gr.Radio(sources, value=sources[0], label="Data")
                idx = gr.Radio(["skewed index", "balanced index (k-means)"], value="skewed index", label="Index")
                tl_btn = gr.Button("Show timeline", variant="primary")
            tl_cards = gr.HTML()
            tl_plot = gr.Plot(show_label=False)
            sizes_plot = gr.Plot(show_label=False)

            def show_timeline(source, index):
                clustering = "skewed" if index.startswith("skewed") else "kmeans"
                if source.startswith("Live"):
                    t = lab.timeline(clustering)
                    if t is None:
                        return T.note("No live timeline in this snapshot."), C.empty("no data"), C.empty("no data")
                    n, c, sizes = t["naive"], t["chunked"], t["sizes"]
                    where = f"Wikipedia corpus, {clustering} index"
                else:
                    n, c = saved.timeline(clustering, "naive"), saved.timeline(clustering, "chunked")
                    sizes = None if cs is None else cs[cs["clustering"] == clustering]["size"].to_numpy()
                    where = f"SIFT1M, {clustering} index, batch 64, nprobe 16"
                    if n is None or c is None:
                        return T.note("Timeline CSVs missing."), C.empty("no data"), C.empty("no data")
                from instrument.timeline import summary

                sn, sc_ = summary(n), summary(c)
                cards_ = T.cards([
                    T.stat_card(f"{_pct(sn['sm_busy_frac'])} → {_pct(sc_['sm_busy_frac'])}", "SMs busy (naive → chunked)",
                                where, C.color("warprag-ivf-chunked")),
                    T.stat_card(f"{_pct(sn['tail_frac'])} → {_pct(sc_['tail_frac'])}",
                                "of the time spent waiting for the last blocks (tail)", "", T.WARN),
                    T.stat_card(f"{sn['nvec_max_over_mean']:.1f}× → {sc_['nvec_max_over_mean']:.1f}×",
                                "work of the biggest block vs the average", "", C.color("warprag-ivf-naive")),
                    T.stat_card(f"{sn['span_us'] / 1e3:.2f} → {sc_['span_us'] / 1e3:.2f}", "kernel time", "", T.ACCENT, "ms"),
                ])
                fig = C.timeline_pair(n, c, f"SM timeline of the IVF scan · {where} · drag the time cursor below")
                if sizes is not None:
                    import pandas as pd
                    sz = C.cluster_sizes(pd.DataFrame({"clustering": clustering, "size": sizes}))
                else:
                    sz = C.empty("no list sizes")
                return cards_, fig, sz

            tl_btn.click(show_timeline, [src, idx], [tl_cards, tl_plot, sizes_plot])
            demo.load(show_timeline, [src, idx], [tl_cards, tl_plot, sizes_plot])
            gr.HTML(T.takeaway("Chunking keeps all 40 SMs busy until the end and halves the idle tail on a "
                               "skewed index. It costs a little extra work, so it pays off when lists are "
                               "uneven and batches are small."))

        # ============================================================ 4 speed vs accuracy
        with gr.Tab("Speed vs accuracy"):
            gr.HTML(T.caption("IVF only searches the <b>nprobe</b> closest groups of passages instead of all of "
                              "them. Fewer groups = faster, but it can miss the best passages. Compare the IVF "
                              "result with the exact (search-everything) result."))
            if not has_lab:
                gr.HTML(T.note("Needs a GPU or a saved snapshot."))
            else:
                vq = lab.questions()
                with gr.Row():
                    qq = gr.Dropdown(vq, value=vq[0] if vq else None, allow_custom_value=live,
                                     label="Question (pre-checked examples where nprobe matters)", scale=5)
                    npr = gr.Radio(NPROBE_CHOICES, value="1", label="nprobe (groups searched)", scale=4)
                    qgen = gr.Checkbox(value=True, label="generate answer", scale=1)
                with gr.Row():
                    gauge = gr.Plot(show_label=False, scale=2)
                    curve = gr.Plot(show_label=False, scale=3)
                q_info = gr.HTML()
                q_answer = gr.HTML()
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<h4 style='margin:0'>Exact search (all passages)</h4>")
                        q_exact = gr.HTML()
                    with gr.Column():
                        gr.HTML("<h4 style='margin:0'>IVF with this nprobe</h4>")
                        q_ivf = gr.HTML()

                def on_quality(q, p, g):
                    if not q:
                        return None, None, "", "", "", ""
                    p = int(p)
                    try:
                        r = lab.quality(q, p, 5, bool(g))
                    except KeyError as e:
                        return None, None, T.note(str(e)), "", "", ""
                    cur = lab.recall_curve()
                    ex_ids = {x["id"] for x in r["exact"]}
                    info = (f'<div class="wr-big">nprobe <b>{p}</b> · search <b>{T.fmt_ms(r["search_ms"])}</b> · '
                            f'found <b>{round(r["recall"] * len(r["exact"]))}</b> of the {len(r["exact"])} exact '
                            f'passages</div>')
                    ans = T.answer_html(q, r["answer"]) if r.get("answer") else ""
                    return (C.recall_gauge(r["recall"], p, len(r["exact"])),
                            C.recall_curve(cur, p) if cur is not None else C.empty("no curve"),
                            info, ans, T.passages_html(r["exact"]),
                            T.passages_html(r["ivf"], exact_ids=ex_ids))

                outs = [gauge, curve, q_info, q_answer, q_exact, q_ivf]
                npr.change(on_quality, [qq, npr, qgen], outs)
                qq.change(on_quality, [qq, npr, qgen], outs)
                demo.load(on_quality, [qq, npr, qgen], outs)
            gr.HTML(T.takeaway("One knob trades speed for accuracy. The curve is measured over hundreds of "
                               "random queries, so the examples above are typical, not cherry-picked."))

        # ============================================================ 5 scale
        with gr.Tab("Scale"):
            gr.HTML(T.caption("The same engines on 1, 5 and 10 million vectors. Exact search must read every "
                              "vector, so its time grows with the data; IVF reads only a few lists."))
            if sc is None:
                gr.HTML(T.note("results/sift1m/scale.csv not found."))
            else:
                ok = sc[~sc["skipped"].astype(bool)]
                top = ok[ok["n"] == ok["n"].max()].set_index("method")
                nmax = int(ok["n"].max())
                gr.HTML(T.cards([
                    T.stat_card(f"{top.loc['warprag-fused', 'lat_p50_ms']:.1f}", f"exact search, one query, "
                                f"{nmax / 1e6:.0f}M vectors", "WarpRAG fused · p50", C.color("warprag-fused"), "ms"),
                    T.stat_card(f"{top.loc['warprag-ivf', 'lat_p50_ms']:.2f}", f"IVF search, one query, "
                                f"{nmax / 1e6:.0f}M vectors", "nlist 4096 · nprobe 16", C.color("warprag-ivf-naive"), "ms"),
                    T.stat_card(f"{nmax * 128 * 4 / 1e9:.1f}", f"GB of vectors at {nmax / 1e6:.0f}M × 128 floats: "
                                f"fits in the T4's 16 GB", "plus norms and ids", T.ACCENT, "GB"),
                    T.stat_card(f"{(nmax * 128 * 4 / 1e9) / (top.loc['warprag-fused', 'lat_p50_ms'] / 1e3):.0f}",
                                "GB/s streamed by the fused kernel at 10M (T4 peak: 320)", "memory-bound", C.color("warprag-fused"), "GB/s"),
                ]))
                metric = gr.Radio(list(C.SCALE_METRICS), value=list(C.SCALE_METRICS)[0], label="Show")
                sc_plot = gr.Plot(C.scale_chart(sc, list(C.SCALE_METRICS)[0]), show_label=False)
                metric.change(lambda m: C.scale_chart(sc, m), [metric], [sc_plot])
                gr.HTML(T.note("Index memory is the size the index must hold (vectors + norms, + ids for IVF). "
                               "The measured values in scale.csv include memory left over from earlier benchmark "
                               "sections; that harness bug is fixed and the next full run will measure it directly."))
            gr.HTML(T.takeaway("Exact search grows linearly (10× data → ~9× time); IVF grows far slower, so the "
                               "gap widens from ~6× at 1M to ~18× at 10M."))

        # ============================================================ 6 under the hood
        with gr.Tab("Under the hood"):
            gr.HTML(T.caption("How the kernels work, and which part of the course each idea comes from."))
            with gr.Tabs():
                with gr.Tab("Fused kernel, step by step"):
                    step = gr.State(0)
                    step_html = gr.HTML(G.fused_step(0))
                    with gr.Row():
                        back = gr.Button("◀ Back")
                        nxt = gr.Button("Next ▶", variant="primary")
                    nxt.click(lambda i: (min(i + 1, len(G.STEPS) - 1), G.fused_step(min(i + 1, len(G.STEPS) - 1))),
                              [step], [step, step_html])
                    back.click(lambda i: (max(i - 1, 0), G.fused_step(max(i - 1, 0))), [step], [step, step_html])
                with gr.Tab("Load-balancing simulator"):
                    gr.HTML(T.caption("A toy GPU scheduler fed with the <b>real list sizes</b> of our IVF index: "
                                      "blocks go to whichever of the 40 SMs frees up first. Change the chunk size "
                                      "and watch the finish line move towards perfect balance."))
                    with gr.Row():
                        sim_idx = gr.Radio(["skewed index", "balanced index (k-means)"], value="skewed index",
                                           label="Index")
                        sim_batch = gr.Radio(["1", "8", "64"], value="1", label="Queries in the batch (16 lists each)")
                        sim_chunk = gr.Radio(["128", "256", "512", "1024", "2048"], value="512", label="Chunk size")
                    sim_cards = gr.HTML()
                    sim_plot = gr.Plot(show_label=False)

                    def simulate(index, batch, chunk):
                        if cs is None:
                            return T.note("cluster_sizes_balance.csv missing"), C.empty("no data")
                        clustering = "skewed" if index.startswith("skewed") else "kmeans"
                        sizes = cs[cs["clustering"] == clustering]["size"].to_numpy()
                        # each query probes 16 lists; queries land in big clusters more often
                        rng = np.random.default_rng(3)
                        probed = np.concatenate([rng.choice(sizes, 16, replace=False, p=sizes / sizes.sum())
                                                 for _ in range(int(batch))])
                        fig, st = C.schedule_pair(probed, int(chunk))
                        (n_name, n), (c_name, c) = list(st.items())
                        return T.cards([
                            T.stat_card(_pct(n["busy"]), f"SMs busy, {n_name}", f"{n['blocks']:,} blocks",
                                        C.color("warprag-ivf-naive")),
                            T.stat_card(_pct(c["busy"]), f"SMs busy, {c_name}", f"{c['blocks']:,} blocks",
                                        C.color("warprag-ivf-chunked")),
                            T.stat_card(f"{n['finish'] / c['finish']:.2f}×", "faster finish with chunking",
                                        "simulation, not a measurement", T.ACCENT)]), fig

                    sim_in = [sim_idx, sim_batch, sim_chunk]
                    for comp in sim_in:
                        comp.change(simulate, sim_in, [sim_cards, sim_plot])
                    demo.load(simulate, sim_in, [sim_cards, sim_plot])
                with gr.Tab("Roofline"):
                    rl = saved.table("roofline.csv")
                    plateau = 0.0
                    if rl is not None and "gflops" in rl:
                        ours = rl[rl["method"].astype(str).str.startswith("warprag") & ~rl["method"].astype(str).str.contains("cublas")]
                        plateau = float(ours["gflops"].max()) if len(ours) else 0.0
                    gr.HTML(T.caption("Below the slanted line a kernel waits for memory; under the flat line it "
                                      "waits for arithmetic. At batch 1 the fused kernel runs at "
                                      f"<b>{h.get('fused_gbs_b1', 0):.0f} GB/s</b>, close to the memory roof; at "
                                      f"large batches our kernels stop at ~{plateau:.0f} GFLOP/s (shared-memory bound) while "
                                      "cuBLAS goes further."))
                    gr.Plot(C.roofline(rl) if rl is not None else C.empty("no data"), show_label=False)
                with gr.Tab("Syllabus map"):
                    gr.HTML(SYLLABUS)
    return demo


SYLLABUS = """<div class="wr-units">
<div class="wr-unit"><div class="u">Unit I</div><div class="t">Quantitative design</div><div class="d">
Roofline and memory-bound estimate (Under the hood → Roofline); Amdahl's law measured on the RAG
pipeline (Ask WarpRAG → time breakdown).</div></div>
<div class="wr-unit"><div class="u">Unit II</div><div class="t">Synchronization</div><div class="d">
Warp shuffles <code>__shfl_xor_sync</code> to merge top-k lists; <code>__syncthreads()</code> around
shared-memory tiles; <code>atomicAdd</code> for k-means centroid sums and IVF list slots.</div></div>
<div class="wr-unit"><div class="u">Unit III</div><div class="t">GPU architecture &amp; CUDA</div><div class="d">
Tiling in shared memory, coalesced loads, register-resident queues, warps and SM scheduling
(Inside the GPU), CUDA Graphs for launch overhead.</div></div>
<div class="wr-unit"><div class="u">Unit IV</div><div class="t">Parallel algorithm design</div><div class="d">
Decomposition into blocks, prefix sums (IVF build, chunk work lists), load balancing by chunking
(Inside the GPU, simulator).</div></div>
<div class="wr-unit"><div class="u">Unit V</div><div class="t">Applied GPU programming</div><div class="d">
PyTorch and FAISS baselines, CuPy + NVRTC kernel loading, the end-to-end RAG application
(Ask WarpRAG).</div></div>
</div>"""


def make_lab(offline: bool, use_llm: bool, saved: Saved):
    from app.live import Replay

    if offline:
        return Replay(saved)
    try:
        from app.live import LiveLab
        return LiveLab(use_llm=use_llm)
    except Exception as e:  # no GPU / no corpus: fall back to the snapshot
        print(f"Live mode unavailable ({type(e).__name__}: {e}); using the saved snapshot.")
        return Replay(saved)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--offline", action="store_true", help="no GPU: saved results + results/demo snapshot")
    ap.add_argument("--no-llm", action="store_true", help="live mode without answer generation")
    ap.add_argument("--dataset", default="sift1m", help="which results/<dataset> to show")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    saved = Saved(a.dataset)
    lab = make_lab(a.offline, not a.no_llm, saved)
    demo = build_app(lab, saved)
    demo.queue(default_concurrency_limit=1)  # one GPU: run requests one at a time
    demo.launch(share=a.share, server_port=a.port, theme=T.theme(), css=T.CSS, js=T.FORCE_LIGHT_JS)


if __name__ == "__main__":
    main()
