"""WarpRAG Performance Lab: the Phase 6 dashboard (Gradio + Plotly).

    python -m app.dashboard --share            # live on a GPU (Kaggle T4), public link
    python -m app.dashboard --share --no-llm   # live, retrieval only (saves GPU memory)
    python -m app.dashboard --offline          # no GPU: saved results + results/demo snapshot

Eleven tabs in presentation order: Overview, Ask WarpRAG, Try adaptive search (live explorer), Your documents,
Benchmark race, Inside the GPU,
Speed vs accuracy, Adaptive IVF (Contribution C), Many users (router), Scale, Under the hood. Every chart can be drawn from saved files, so the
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
from app.results import (ADAPTIVE_DATASETS, Saved, adaptive_headline, expected_index_gb,  # noqa: E402
                         load_adaptive, matched_recall)

NPROBE_CHOICES = ["1", "2", "4", "8", "16", "32", "64"]
QUESTION_MAX = 300  # characters kept from a typed question


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------- tab 0: overview
def overview_cards(h: dict, ah: dict | None = None) -> str:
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
    if ah and "speedup" in ah:
        items.append(T.stat_card(f"+{_pct(ah['speedup'] - 1)}", f"more queries/s at the same recall "
                                 f"({ah['gain_recall']:.2f}): a <b>learned model gives each question its own nprobe</b>",
                                 f"{ah['label'].split(' (')[0]} · batch {ah['batch']:,}",
                                 C.color("warprag-ivf-adaptive")))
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
<li><b>Try adaptive search</b>: your question, live: which groups the model scans and why, vs normal IVF and exact search.</li>
<li><b>Your documents</b>: ask your own books (indexed before the talk) or a file you upload now; answers cite the page.</li>
<li><b>Benchmark race</b>: CPU vs PyTorch vs FAISS vs our CUDA kernels on the same data, live.</li>
<li><b>Inside the GPU</b>: which SM ran which block, and when: why load balancing matters.</li>
<li><b>Speed vs accuracy</b>: turn one knob (nprobe) and see recall, time and the answer change.</li>
<li><b>Adaptive IVF</b>: a small learned model decides, per question, how many groups are worth searching.</li>
<li><b>Many users (router)</b>: 1 to 4,096 simulated users at once on the GPU; the router picks normal or adaptive IVF from measurements.</li>
<li><b>Scale</b>: 1M → 10M vectors.</li>
<li><b>Under the hood</b>: how the kernels work, step by step, and which syllabus unit each uses.</li>
</ol>"""



# ---------------------------------------------------------------- tab 1: ask (retrieval inspection)
def ask_inspection_line(ins: dict) -> str:
    """Under the search time: how many of the exact top-k this engine found and, for IVF, the groups searched."""
    parts = [f'found <b>{ins["found"]}</b> of the {ins["k"]} passages exact search returns']
    if ins.get("groups_scanned"):
        parts.append(f'searched <b>{ins["groups_scanned"]}</b> of {ins["groups_total"]} groups for this question')
    return f'<div class="wr-caption">{" · ".join(parts)}</div>'


# ---------------------------------------------------------------- tab 5: adaptive IVF (Contribution C)
ENGINE_NAMES = {"plain": "Normal IVF (fixed nprobe)", "fixed": "Two rounds, fixed budget",
                "ratio": "Distance-ratio rule (no ML)", "gain": "Learned budget (ours)", "faiss": "FAISS IVF (GPU)"}


def adaptive_cards(h: dict) -> str:
    if "speedup" not in h:
        return T.note("No adaptive results for this dataset.")
    t, items = h["target"], []
    items.append(T.stat_card(f"+{_pct(h['speedup'] - 1)}", f"queries/s vs normal IVF at the same recall "
                             f"({h['gain_recall']:.3f})", f"{h['gain_qps']:,.0f} vs {h['plain_qps']:,.0f} q/s · batch "
                             f"{h['batch']:,} · normal IVF interpolated between nprobe values",
                             C.color("warprag-ivf-adaptive")))
    items.append(T.stat_card(f"−{_pct(h['vec_saving'])}", "vectors scanned per query for that recall",
                             f"{h['gain_lists']:.1f} lists on average vs {h['plain_lists']:.1f}",
                             C.color("warprag-ivf-chunked")))
    if "vs_faiss" in h:
        items.append(T.stat_card(f"{h['vs_faiss']:.2f}×", f"FAISS IVF's throughput at the same recall "
                                 f"({h['gain_recall']:.3f})", "FAISS interpolated between its nprobe values",
                                 C.color("faiss-ivf-gpu")))
    if "band" in h:
        lo, hi = h["band"]
        items.append(T.stat_card(f"{lo:.2f}–{hi:.2f}", "recall range where the learned budget is the fastest "
                                 "engine", "below: the 2-round overhead wins; above: nearly every list is needed",
                                 T.GOOD))
    if "policy_ms_b1" in h:
        items.append(T.stat_card(f"+{h['policy_ms_b1']:.2f}", "per call for the model at batch 1 (fused "
                                 f"kernel; {h.get('policy_ms_b1_unfused', 0):.1f} ms in CuPy): single queries "
                                 "get slower", f"p50 {h.get('p50_b1_gain', 0):.2f} vs {h.get('p50_b1_plain', 0):.2f} ms",
                                 T.WARN, "ms"))
    return T.cards(items)


def adaptive_table(a) -> str:
    m = matched_recall(a)
    if m.empty:
        return ""
    targets = sorted(m["target"].unique())
    head = "".join(f"<th>recall ≥ {t:.2f}</th>" for t in targets)
    rows = []
    for eng in ("plain", "fixed", "ratio", "gain", "faiss"):
        cells = []
        for t in targets:
            r = m[(m["target"] == t) & (m["engine"] == eng)]
            best = m[m["target"] == t]["qps"].max()
            if r.empty:
                cells.append("<td>–</td>")
                continue
            r = r.iloc[0]
            work = f"{r['avg_vectors']:,.0f} vec" if r["avg_vectors"] == r["avg_vectors"] else f"nprobe {r['param']:.0f}"
            cls = ' class="best"' if r["qps"] == best else ""
            cells.append(f"<td{cls}>{r['qps']:,.0f} q/s<br><small>{work} · recall {r['recall10']:.3f}</small></td>")
        rows.append(f"<tr><td>{ENGINE_NAMES[eng]}</td>{''.join(cells)}</tr>")
    return (f'<table class="wr-table"><tr><th>fastest setting reaching the recall (batch {a.big:,})</th>{head}</tr>'
            + "".join(rows) + "</table>")


def adaptive_lams(a) -> list[float]:
    """λ values of the sweep, largest first: effort 1 = cheapest (fewest lists)."""
    return sorted(a.at(a.big, "gain")["param"].unique(), reverse=True)


def adaptive_knob(a, batch: int, effort: int) -> tuple[float, str]:
    lams = adaptive_lams(a)
    lam = lams[min(max(int(effort), 1), len(lams)) - 1]
    g = a.at(batch, "gain")
    r = g.loc[(g["param"] - lam).abs().idxmin()]
    spread = ""
    if a.lists is not None:
        ls = a.lists[a.lists["policy"] == "gain"]
        if len(ls):
            q = ls.loc[(ls["param"] - lam).abs().idxmin()]
            if q["lists_p90"] > q["lists_p10"]:
                spread = f" (10% of questions get ≤ {q['lists_p10']:.0f}, 10% get ≥ {q['lists_p90']:.0f})"
    plain = a.at(batch, "plain")
    reach = plain[plain["recall10"] >= r["recall10"]]
    cmp_ = ""
    if len(reach):
        p = reach.loc[reach["qps"].idxmax()]
        cmp_ = (f"<br>Normal IVF needs <b>nprobe {p['param']:.0f}</b> for this recall: "
                f"<b>{p['qps']:,.0f}</b> q/s, {p['avg_vectors']:,.0f} vectors per question.")
    else:
        cmp_ = "<br>Normal IVF cannot reach this recall with 64 lists."
    return lam, (f'<div class="wr-big">λ = {lam:.2g} → recall <b>{r["recall10"]:.3f}</b> · '
                 f'<b>{r["avg_lists"]:.1f}</b> lists per question on average{spread} · '
                 f'<b>{r["qps"]:,.0f}</b> q/s · {r["avg_vectors"]:,.0f} vectors per question{cmp_}</div>')



# ---------------------------------------------------------------- tab: try adaptive search (live explorer)
def explorer_cards(x: dict) -> str:
    k, ours, plain = x["k"], C.color("warprag-ivf-adaptive"), C.color("warprag-ivf-chunked")
    saved = x["vectors_saved"]
    vec = f"−{_pct(saved)}" if saved >= 0 else f"+{_pct(-saved)}"
    return T.cards([
        T.stat_card(vec, "<b>vectors scanned</b> by adaptive IVF vs normal IVF for this question",
                    f"{x['vectors_adaptive']:,} vs {x['vectors_plain']:,} vectors", ours),
        T.stat_card(f"{x['m_kernel']} vs {x['plain_nprobe']}", "groups scanned (adaptive vs normal IVF)",
                    f"exact-search oracle needed {x['m_oracle']}{'+' if x['oracle_beyond'] else ''}", plain),
        T.stat_card(f"{round(x['recall_adaptive'] * k)}/{k} vs {round(x['recall_plain'] * k)}/{k}",
                    "of the exact top-10 found (adaptive vs normal IVF)", "recall@10, against exact search", T.GOOD),
        T.stat_card(f"{x['lat_adaptive_ms']:.2f} vs {x['lat_plain_ms']:.2f}", "batch-1 latency (adaptive vs normal IVF)",
                    "median of 20 production searches; the ~1 ms model pays off in batches, not here", T.WARN, "ms"),
    ])


def explorer_check(x: dict) -> str:
    if x["decision_matches"]:
        return (f'<div class="wr-ok">✓ This explanation reproduces the GPU kernel\'s decision: the cost rule keeps '
                f'<b>{x["m_kernel"]}</b> groups, the same budget the fused policy kernel chose in the real search.</div>')
    return T.note(f"⚠ The explanation's budget ({x['m_model']}) differs from the GPU kernel's ({x['m_kernel']}) "
                  "for this question (a floating-point tie in the cost rule). The cards use the kernel's decision.")


def explorer_story(x: dict) -> str:
    return (f'<div class="wr-big">{T.esc(x["verdict"])}</div>'
            '<div class="wr-caption">Two separate steps: <b>1.</b> the model (150 gradient-boosted trees, run in a '
            'CUDA kernel) predicts how many true neighbours each group holds (bars); <b>2.</b> the cost rule keeps '
            'groups, nearest first, while a predicted neighbour is worth more than λ × the vectors it costs '
            '(dotted line; its peak is the budget). Diamonds are the truth from exact search. The <b>oracle</b> is '
            'the shortest run of nearest groups holding all 10 exact neighbours (the minimum for this ranking).</div>')


def _with_group(passages: list[dict]) -> list[dict]:
    out = []
    for p in passages:
        q = dict(p)
        if p.get("group_rank"):
            q["title"] = f"{p.get('title', '')} · from group #{p['group_rank']}"
        out.append(q)
    return out



# ---------------------------------------------------------------- tab: your documents (knowledge base 2)
def kb_cards(info: dict, what: str) -> str:
    t = info.get("extract_s", 0) + info.get("embed_s", 0)
    return T.cards([
        T.stat_card(f"{info['docs']}", f"{what}", ", ".join(d["title"] for d in info.get("doc_list", []))[:120],
                    T.ACCENT),
        T.stat_card(f"{info['pages']:,}", "pages", f"{info['words']:,} words", C.color("warprag-ivf-chunked")),
        T.stat_card(f"{info['passages']:,}", "passages of ~150 words, each with its page",
                    "searched by WarpRAG fused exact search", C.color("warprag-fused")),
        T.stat_card(f"{t:.1f}", "to read and embed the text", f"extract {info.get('extract_s', 0):.1f} s · "
                    f"embed (MiniLM, GPU) {info.get('embed_s', 0):.1f} s", T.GOOD, "s"),
    ])


def kb_answer(question: str, r: dict) -> tuple[str, str, str]:
    """(header, answer card, passages) for a knowledge-base answer."""
    head = (f'<div class="wr-big">Searched <b>{r["n_passages"]:,}</b> passages in <b>{T.fmt_ms(r["search_ms"])}</b> '
            f'with WarpRAG fused exact search</div>'
            '<div class="wr-caption">Exact search: every passage is compared, so nothing is missed. At this size '
            'it is faster than IVF\'s fixed costs; IVF pays off at scale (Scale tab).</div>')
    ans = T.answer_html(question, r["answer"], r["passages"] if r.get("generate_ms") else None)
    return head, ans, T.passages_html(r["passages"])



# ---------------------------------------------------------------- tab: many users (measured router)
USER_CHOICES = ["1", "4", "16", "64", "256", "1024", "4096"]


def crowd_cards(x: dict) -> str:
    from app.router import LABEL
    used, res = x["used"], x["results"]
    u = res[used]
    if x["mode"] == "auto":
        how = f"router's choice: {x['reason']}"
    else:
        how = f"forced; the router would pick {LABEL[x['router']]}"
    who = "SQuAD test questions as users" + (" + your question" if x.get("own_question") else "")
    rec = "–" if u["recall10"] is None else f"{u['recall10']:.3f}"
    return T.cards([
        T.stat_card(f"{x['n']:,}", "users served in one GPU batch", who, T.ACCENT),
        T.stat_card(LABEL[used], "engine used", how, C.color(C_ENGINE[used])),
        T.stat_card(f"{u['batch_ms']:.1f}", f"for the whole batch · {u['qps']:,.0f} questions/s",
                    "saved measurement (offline)" if x.get("replayed") else "measured now, median of 3 calls",
                    T.GOOD, "ms"),
        T.stat_card(rec, "recall@10 against exact search", "on these test questions", C.color("warprag-fused")),
    ])


def crowd_line(x: dict) -> str:
    from app.router import LABEL
    res = x["results"]
    parts = [f'{LABEL[e]}: <b>{v["qps"]:,.0f}</b> q/s ({v["batch_ms"]:.1f} ms)' for e, v in res.items()]
    fastest = max(res, key=lambda e: res[e]["qps"])
    ok = "✓ the router's pick was the faster engine in this run" if fastest == x["router"] else \
        "✗ in this run the other engine was faster (measurement noise near the crossover)"
    co = f"measured crossover: adaptive IVF from {x['crossover']:,} questions per batch" if x.get("crossover") \
        else "adaptive IVF was never faster in the measured sweep"
    if x.get("replayed"):
        return (f'<div class="wr-caption">Saved measurements at this batch size (offline replay): {" · ".join(parts)}. '
                f'{co}.</div>')
    return f'<div class="wr-caption">Both engines ran on this batch: {" · ".join(parts)}. {ok}. {co}.</div>'


C_ENGINE = {"plain": "warprag-ivf-chunked", "adaptive": "warprag-ivf-adaptive"}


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
    adaptive = {ds: a for ds in ADAPTIVE_DATASETS if (a := load_adaptive(ds)) is not None}
    ah = {ds: adaptive_headline(a) for ds, a in adaptive.items()}

    with gr.Blocks(title="WarpRAG Performance Lab") as demo:
        gr.HTML(T.header(live, detail))

        # ============================================================ 0 overview
        with gr.Tab("Overview"):
            gr.HTML(T.caption("<b>WarpRAG</b> finds the passages an AI assistant needs to answer a question. "
                              "We wrote the search engine from scratch in CUDA and measured it against the "
                              "industry standards (FAISS, PyTorch) on a Tesla T4."))
            gr.HTML(pipeline_strip(h.get("pipeline")))
            gr.HTML(overview_cards(h, next(iter(ah.values()), None)))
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
                    ins = r.get("inspect") or {}
                    shown, ex_ids = r["passages"], None
                    if "found" in ins:
                        shown, ex_ids = ins["passages"], set(ins["exact_ids"])
                        head += ask_inspection_line(ins)
                    return (head, T.answer_html(q, r["answer"], r["passages"] if r.get("generate_ms") else None),
                            C.amdahl_bar(r["embed_ms"], r["search_ms"], r["generate_ms"]),
                            T.passages_html(shown, exact_ids=ex_ids))

                def on_cmp(q):
                    rows = lab.compare(q) if q else []
                    return gr.update(value=C.engine_compare(rows), visible=True)

                ask.click(on_ask, [question, engine, k, gen], [big, answer, amdahl, passages])
                cmp_btn.click(on_cmp, [question], [cmp_plot])
                demo.load(on_ask, [question, engine, k, gen], [big, answer, amdahl, passages])
            gr.HTML(T.takeaway("The vector search is a tiny slice of the total time; the language model "
                               "dominates. That is Amdahl's law: the faster search matters most when the "
                               "database grows to millions of passages or many users ask at once."))

        # ============================================================ 1b try adaptive search (live)
        with gr.Tab("Try adaptive search"):
            gr.HTML(T.caption("Ask anything and watch the <b>learned model decide, on the GPU, how many groups of "
                              "passages your question needs</b>, compared with normal IVF (the same number for "
                              "everyone) and with exact search (the truth)."))
            eq = lab.explorer_questions() if lab is not None and hasattr(lab, "explorer_questions") else []
            if not eq:
                gr.HTML(T.note("Needs a GPU with the RAG corpus (live), or a snapshot recorded with "
                               "<code>python -m app.snapshot</code>."))
            else:
                ed = lab.adaptive_defaults()
                lams = ed["lams"]
                start = int(np.argmin([abs(np.log(l / ed["lam95"])) for l in lams])) + 1 if lams else 1
                with gr.Row():
                    ex_q = gr.Dropdown(eq, value=eq[0], allow_custom_value=live, scale=5,
                                       label="Question" + (" (type your own)" if live else " (offline: recorded questions)"))
                    ex_go = gr.Button("Explain the search", variant="primary", scale=1)
                ex_eff = gr.Slider(1, max(len(lams), 2), step=1, value=start,
                                   label="Effort: how much may the model scan? (λ = price of one vector; right = "
                                         "cheaper vectors = more groups)")
                ex_check = gr.HTML()
                ex_cards = gr.HTML(T.note("Pick or type a question and press <b>Explain the search</b>."))
                ex_plot = gr.Plot(show_label=False)
                ex_story = gr.HTML()
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<h4 style='margin:0'>Adaptive IVF (ours)</h4>")
                        ex_ad = gr.HTML()
                    with gr.Column():
                        gr.HTML("<h4 style='margin:0'>Normal IVF</h4>")
                        ex_pl = gr.HTML()
                    with gr.Column():
                        gr.HTML("<h4 style='margin:0'>Exact search (truth)</h4>")
                        ex_ex = gr.HTML()

                def on_explain(q, eff):
                    if not q:
                        return "", T.note("Pick or type a question."), None, "", "", "", ""
                    lam = lams[min(max(int(eff), 1), len(lams)) - 1] if lams else None
                    try:
                        x = lab.explain(q, lam)
                    except KeyError as e:
                        return "", T.note(str(e)), None, "", "", "", ""
                    except Exception as e:  # noqa: BLE001 - keep the demo alive; say what failed
                        return "", T.note(f"The GPU search failed ({type(e).__name__}: {T.esc(str(e))[:200]})."), \
                            None, "", "", "", ""
                    ex_ids = set(x["exact_ids"])
                    pas = x["passages"]
                    return (explorer_check(x), explorer_cards(x), C.adaptive_explain(x), explorer_story(x),
                            T.passages_html(_with_group(pas["adaptive"]), exact_ids=ex_ids),
                            T.passages_html(_with_group(pas["plain"]), exact_ids=ex_ids),
                            T.passages_html(_with_group(pas["exact"])))

                ex_out = [ex_check, ex_cards, ex_plot, ex_story, ex_ad, ex_pl, ex_ex]
                ex_go.click(on_explain, [ex_q, ex_eff], ex_out)
                ex_q.input(on_explain, [ex_q, ex_eff], ex_out)
                ex_eff.release(on_explain, [ex_q, ex_eff], ex_out)
            gr.HTML(T.takeaway("Easy questions stop after a few groups, hard ones get more: the work follows the "
                               "question. Compare <b>vectors scanned</b>, not just groups (groups differ in size). "
                               "At batch 1 the model's ~1 ms makes adaptive IVF slower; its speed-up comes in "
                               "batches (Adaptive IVF tab)."))

        # ============================================================ 1c your documents (knowledge base 2)
        with gr.Tab("Your documents"):
            gr.HTML(T.caption("WarpRAG on <b>your own documents</b>: books indexed before the talk (the library) or a "
                              "file uploaded now. Answers cite the book and page. This knowledge base is separate "
                              "from Wikipedia; adaptive IVF stays on Wikipedia, where its model was trained."))
            if not live:
                gr.HTML(T.note("Needs the live GPU dashboard (documents are embedded and searched on the GPU)."))
            else:
                kb_gen = gr.Checkbox(value=True, label="generate an answer")
                gr.HTML('<h3 style="margin:10px 0 4px">Library</h3>')
                lib = lab.library_info()
                if lib is None:
                    gr.HTML(T.note("No library loaded. Index your books once with <code>python -m rag.library build "
                                   "--name library /kaggle/input/&lt;books&gt;/*.pdf</code> (notebook cell), then "
                                   "restart the dashboard."))
                else:
                    gr.HTML(kb_cards(lib, "books in the library"))
                    with gr.Row():
                        lib_q = gr.Textbox(label="Ask the library", placeholder="e.g. What does chapter 3 say about …",
                                           scale=5)
                        lib_go = gr.Button("Ask", variant="primary", scale=1)
                    lib_head, lib_ans, lib_pas = gr.HTML(), gr.HTML(), gr.HTML()

                    def on_lib(q, g):
                        if not (q or "").strip():
                            return T.note("Type a question."), "", ""
                        try:
                            return kb_answer(q, lab.kb_ask("library", q[:QUESTION_MAX], 5, bool(g)))
                        except Exception as e:  # noqa: BLE001
                            return T.note(f"{type(e).__name__}: {T.esc(str(e))[:200]}"), "", ""

                    lib_go.click(on_lib, [lib_q, kb_gen], [lib_head, lib_ans, lib_pas])
                    lib_q.submit(on_lib, [lib_q, kb_gen], [lib_head, lib_ans, lib_pas])

                gr.HTML('<h3 style="margin:16px 0 4px">Upload a document</h3>')
                gr.HTML(T.note("PDF, TXT or MD, up to 25 MB and 600 pages; scanned PDFs without a text layer are "
                               "refused. Your upload is visible only in this browser and kept for a short time."))
                up_id = gr.State(None)
                up_file = gr.File(label="Document", file_types=[".pdf", ".txt", ".md"], type="filepath")
                up_status = gr.HTML()
                with gr.Row():
                    up_q = gr.Textbox(label="Ask your document", scale=5)
                    up_go = gr.Button("Ask", variant="primary", scale=1)
                up_head, up_ans, up_pas = gr.HTML(), gr.HTML(), gr.HTML()

                def on_upload(path):
                    if not path:
                        return None, ""
                    try:
                        uid, info = lab.kb_upload(path)
                    except Exception as e:  # noqa: BLE001 - extraction / limit errors are shown, not raised
                        return None, T.note(f"Could not index this file: {T.esc(str(e))[:240]}")
                    return uid, kb_cards(info, "document indexed just now")

                def on_up_ask(uid, q, g):
                    if not uid:
                        return T.note("Upload a document first."), "", ""
                    if not (q or "").strip():
                        return T.note("Type a question."), "", ""
                    try:
                        return kb_answer(q, lab.kb_ask(uid, q[:QUESTION_MAX], 5, bool(g)))
                    except Exception as e:  # noqa: BLE001
                        return T.note(f"{type(e).__name__}: {T.esc(str(e))[:200]}"), "", ""

                up_file.upload(on_upload, [up_file], [up_id, up_status])
                up_go.click(on_up_ask, [up_id, up_q, kb_gen], [up_head, up_ans, up_pas])
                up_q.submit(on_up_ask, [up_id, up_q, kb_gen], [up_head, up_ans, up_pas])
            gr.HTML(T.takeaway("The same GPU search answers questions about your own books, with page citations. "
                               "A few thousand passages need no index: exact search is already sub-millisecond."))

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

        # ============================================================ 5 adaptive IVF (Contribution C)
        with gr.Tab("Adaptive IVF"):
            gr.HTML(T.caption("Normal IVF searches the same number of groups (<b>nprobe</b>) for every question, "
                              "sized for the hardest ones. Here a small <b>learned model</b> (gradient-boosted "
                              "trees, evaluated inside a CUDA kernel) looks at each question after a first quick "
                              "look at 2 groups and predicts how many true neighbours each further group still "
                              "holds; every question then scans only the groups worth their cost."))
            if not adaptive:
                gr.HTML(T.note("No adaptive results yet: run <code>python -m bench.run_bench --sections adaptive"
                               "</code> on a GPU."))
            else:
                first = next(iter(adaptive))
                prof = adaptive[first].profile
                stage_ms = {}
                if prof is not None and len(prof[(prof["batch"] == 1) & (prof["policy"] == "gain")]):
                    stage_ms = prof[(prof["batch"] == 1) & (prof["policy"] == "gain")].iloc[0].to_dict()
                gr.HTML(T.pipeline([(f"1 question · {adaptive[first].label.split(' (')[0]}", "batch 1"),
                                    ("rank 64 nearest groups", T.fmt_ms(stage_ms["coarse_ms"]) if stage_ms else ""),
                                    ("round 1: scan 2 groups", T.fmt_ms(stage_ms["round1_ms"]) if stage_ms else ""),
                                    ("model: how many more?", T.fmt_ms(stage_ms["policy_ms"]) if stage_ms else ""),
                                    ("round 2 + merge", T.fmt_ms(stage_ms["round2_ms"] + stage_ms["merge_ms"])
                                     if stage_ms else "")], hot=3))
                with gr.Row():
                    ds_in = gr.Radio([(ADAPTIVE_DATASETS[d], d) for d in adaptive], value=first, label="Data",
                                     scale=3)
                    batch_in = gr.Radio(["4096", "16"], value="4096", label="Queries per call (batch)", scale=1)
                ad_cards = gr.HTML()
                ad_table = gr.HTML()
                with gr.Tabs():
                    with gr.Tab("Speed vs accuracy"):
                        n_lam = len(adaptive_lams(adaptive[first]))
                        effort = gr.Slider(1, n_lam, step=1, value=n_lam // 2 + 1,
                                           label="How much may the model scan? (λ = price of one vector; "
                                                 "right = lower price = more groups, higher recall)")
                        knob_info = gr.HTML()
                        ad_qps = gr.Plot(show_label=False)
                    with gr.Tab("Work per question"):
                        with gr.Row():
                            ad_cost = gr.Plot(show_label=False)
                            ad_hist = gr.Plot(show_label=False)
                    with gr.Tab("Where the time goes"):
                        ad_stages = gr.Plot(show_label=False)
                        gr.HTML(T.note("Fusing the whole policy (sub-centroid distances, 26 features, tree walk, "
                                       "budget scan) into one kernel with one block per question cut its cost "
                                       "several-fold; it is still the price a single query pays."))
                    with gr.Tab("Round 2 on the GPU"):
                        ad_tl_cards = gr.HTML()
                        ad_tl = gr.Plot(show_label=False)

                def default_effort(a):
                    lams, target = adaptive_lams(a), a.model.get("lam_recall95")
                    if target is None:
                        return len(lams) // 2 + 1
                    return int(np.argmin([abs(np.log(l / target)) for l in lams])) + 1

                def knob(ds, batch, eff):
                    a = adaptive[ds]
                    lam, info = adaptive_knob(a, int(batch), eff)
                    band = ah[ds].get("band") if int(batch) == a.big else None
                    return info, C.adaptive_recall_qps(a, int(batch), highlight=lam, band=band)

                def show_dataset(ds, batch):
                    a, hh = adaptive[ds], ah[ds]
                    eff = default_effort(a)
                    info, qfig = knob(ds, batch, eff)
                    hist = C.adaptive_lists_hist(a, hh.get("plain_nprobe"), hh.get("gain_recall"))
                    stages = C.adaptive_stages(a.profile) if a.profile is not None else C.empty("no profile")
                    if a.timeline:
                        tl = C.timeline_pair(a.timeline["naive"], a.timeline["chunked"],
                                             f"Round 2 of the adaptive search · {a.label.split(' (')[0]} · batch 64 "
                                             "· every question has its own budget")
                        r2, sk = hh.get("round2_ms", {}), hh.get("round2_skew", {})
                        tl_cards = T.cards([
                            T.stat_card(f"{sk.get('naive', 0):.1f}× → {sk.get('chunked', 0):.1f}×",
                                        "work of the biggest block vs the average (naive → chunked)", "",
                                        C.color("warprag-ivf-chunked")),
                            T.stat_card(f"{r2.get('naive', 0):.2f} → {r2.get('chunked', 0):.2f}", "round-2 time "
                                        "(naive → chunked)", "the GPU's block scheduler already hides the imbalance",
                                        T.WARN, "ms")])
                    else:
                        tl, tl_cards = C.empty("no round-2 timeline"), ""
                    return (adaptive_cards(hh), adaptive_table(a), gr.update(maximum=len(adaptive_lams(a)), value=eff),
                            info, qfig, C.adaptive_recall_cost(a), hist, stages, tl_cards, tl)

                outs = [ad_cards, ad_table, effort, knob_info, ad_qps, ad_cost, ad_hist, ad_stages, ad_tl_cards, ad_tl]
                ds_in.change(show_dataset, [ds_in, batch_in], outs)
                batch_in.change(knob, [ds_in, batch_in, effort], [knob_info, ad_qps])
                effort.release(knob, [ds_in, batch_in, effort], [knob_info, ad_qps])
                demo.load(show_dataset, [ds_in, batch_in], outs)
            gr.HTML(T.takeaway("Most questions are easy and stop after a few groups; the model spends the saved "
                               "work on the hard ones. In batches of thousands that is 22–50% more questions per "
                               "second at the same accuracy (95%). The model costs about a millisecond per call, "
                               "so for small batches (1–16 questions) normal IVF is still faster: switch the batch "
                               "to 16 to see it."))

        # ============================================================ 5b many users: measured router
        with gr.Tab("Many users (router)"):
            gr.HTML(T.caption("<b>Simulated users, real GPU measurements.</b> Each user is one of 4,096 SQuAD test "
                              "questions (never used for training), all arriving at once as one batch. Adaptive IVF "
                              "pays about 1 ms per call for its model, so whether it beats normal IVF depends on how "
                              "many questions arrive together. The router picks the engine from measurements."))
            rt = lab.router() if lab is not None and hasattr(lab, "router") else None
            if rt is None:
                gr.HTML(T.note("No router measurements yet: run <code>python -m bench.router_sweep</code> on a GPU "
                               "(notebook cell), which writes results/rag/router_sweep.csv."))
            else:
                with gr.Row():
                    cr_n = gr.Radio(USER_CHOICES, value="1", label="Users asking at the same time", scale=3)
                    cr_mode = gr.Radio([("Router decides", "auto"), ("Force normal IVF", "plain"),
                                        ("Force adaptive IVF", "adaptive")], value="auto", label="Engine", scale=2)
                with gr.Row():
                    cr_q = gr.Textbox(label="Your question (rides along with the simulated users)" if live else
                                      "Your question (live mode only)", interactive=live, scale=5)
                    cr_go = gr.Button("Serve the crowd", variant="primary", scale=1)
                cr_cards = gr.HTML(T.note("Pick how many users ask at once and press <b>Serve the crowd</b>."))
                cr_line = gr.HTML()
                cr_plot = gr.Plot(C.router_chart(rt), show_label=False)
                cr_own = gr.HTML()

                def on_crowd(n, mode, q):
                    try:
                        x = lab.crowd(int(n), mode, (q or "")[:QUESTION_MAX] if live else None)
                    except Exception as e:  # noqa: BLE001 - keep the demo alive; say what failed
                        return T.note(f"{type(e).__name__}: {T.esc(str(e))[:240]}"), "", gr.update(), ""
                    own = ""
                    if x.get("passages"):
                        from app.router import LABEL
                        own = (f'<h4 style="margin:6px 0">Your question, answered inside the batch of {x["n"]:,} by '
                               f'{LABEL[x["used"]]}</h4>' + T.passages_html(x["passages"], exact_ids=set(x["exact_ids"])))
                    return (crowd_cards(x), crowd_line(x),
                            C.router_chart(lab.router(), x["n"], x["used"], x["results"], bool(x.get("replayed"))), own)

                cr_out = [cr_cards, cr_line, cr_plot, cr_own]
                cr_go.click(on_crowd, [cr_n, cr_mode, cr_q], cr_out)
                cr_n.change(on_crowd, [cr_n, cr_mode, cr_q], cr_out)
                cr_mode.change(on_crowd, [cr_n, cr_mode, cr_q], cr_out)
                if live:
                    with gr.Row():
                        cr_re = gr.Button("Re-measure the crossover on this GPU (~30 s)", scale=1)
                        cr_re_msg = gr.HTML()

                    def on_remeasure():
                        try:
                            m = lab.remeasure_router()
                        except Exception as e:  # noqa: BLE001
                            return T.note(f"{type(e).__name__}: {T.esc(str(e))[:240]}"), gr.update()
                        co = f"adaptive IVF from {m['crossover']:,} questions" if m["crossover"] else "no crossover"
                        return T.note(f"Re-measured on this GPU: {co}."), C.router_chart(lab.router())

                    cr_re.click(on_remeasure, None, [cr_re_msg, cr_plot])
            gr.HTML(T.takeaway("Few questions at once: normal IVF (the model's fixed cost dominates). Many at once: "
                               "adaptive IVF (it scans far fewer vectors). The router turns adaptive IVF's small-batch "
                               "weakness into a measured, workload-aware decision."))

        # ============================================================ 6 scale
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

        # ============================================================ 7 under the hood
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
(Inside the GPU, simulator); variable work per query through masked work lists (Adaptive IVF).</div></div>
<div class="wr-unit"><div class="u">Unit V</div><div class="t">Applied GPU programming</div><div class="d">
PyTorch and FAISS baselines, CuPy + NVRTC kernel loading, the end-to-end RAG application
(Ask WarpRAG), and a learned model (gradient-boosted trees) evaluated inside a CUDA kernel
to give each query its own search budget (Adaptive IVF).</div></div>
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
    demo.launch(share=a.share, server_port=a.port, theme=T.theme(), css=T.CSS, js=T.FORCE_LIGHT_JS,
                max_file_size="25mb")  # uploads in Your documents (rag.library.UPLOAD_LIMITS)


if __name__ == "__main__":
    main()
