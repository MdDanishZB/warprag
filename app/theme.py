"""Look of the WarpRAG Performance Lab: Gradio theme, CSS and small HTML building blocks.

Light, high-contrast design (it is shown on a projector). Method colours come from
bench/plot_style.py so a method has the same colour in every chart and card.
"""
from __future__ import annotations

import html

ACCENT = "#2a78d6"
INK, MUTED, LINE, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3dd", "#f7f7f4"
GOOD, WARN = "#0f8a5f", "#c2410c"


def theme():
    import gradio as gr

    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
    ).set(
        body_background_fill=SURFACE,
        block_background_fill="#ffffff",
        block_border_color=LINE,
        block_shadow="0 1px 2px rgba(0,0,0,.04)",
        button_primary_background_fill=ACCENT,
        button_primary_background_fill_hover="#1f63b5",
        button_primary_text_color="#ffffff",
    )


CSS = f"""
.gradio-container {{ max-width: 1280px !important; width: 100% !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}

/* header */
.wr-header {{ display:flex; align-items:center; justify-content:space-between; gap:16px;
  padding: 18px 22px; border-radius: 14px; color:#fff;
  background: linear-gradient(120deg, #13294b 0%, #1d4f91 55%, {ACCENT} 100%); }}
.wr-header h1 {{ margin:0; font-size: 28px; font-weight: 800; letter-spacing:-.02em; color:#fff; }}
.wr-header p {{ margin:4px 0 0; opacity:.85; font-size:14px; color:#fff; }}
.wr-badge {{ font-size: 13px; font-weight:600; padding:6px 12px; border-radius:999px; white-space:nowrap;
  background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.35); color:#fff; }}
.wr-badge.live::before {{ content:"●"; color:#5eead4; margin-right:6px; }}
.wr-badge.offline::before {{ content:"◌"; margin-right:6px; }}

/* captions */
.wr-caption {{ font-size: 15px; color:{INK}; margin: 2px 0 6px; line-height:1.5; }}
.wr-caption b {{ color:{ACCENT}; }}
.wr-takeaway {{ margin-top: 8px; padding: 10px 14px; border-left: 4px solid {GOOD}; background:#eefaf4;
  border-radius: 6px; font-size: 15px; color:{INK}; }}
.wr-takeaway::before {{ content:"Takeaway  "; font-weight:700; color:{GOOD}; }}
.wr-note {{ font-size: 12.5px; color:{MUTED}; }}
.wr-cite {{ background:#e8eefc; color:{ACCENT}; border-radius:4px; padding:0 3px; font-weight:700; }}
.wr-sources {{ list-style:none; margin:10px 0 0; padding:8px 0 0; border-top:1px solid {LINE}; font-size:12.5px;
  color:{MUTED}; display:flex; flex-wrap:wrap; gap:4px 14px; }}
.wr-sources li.used {{ color:{INK}; font-weight:700; }}
.wr-checks td, .wr-checks th {{ text-align:left !important; }}
.wr-ok {{ font-size: 13px; color:{GOOD}; border-left: 3px solid {GOOD}; padding: 4px 10px; }}

/* stat cards */
.wr-cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
.wr-cards.three {{ grid-template-columns: repeat(3, 1fr); }}
@media (max-width: 900px) {{ .wr-cards.three {{ grid-template-columns: 1fr; }} }}
.wr-card {{ background:#fff; border:1px solid {LINE}; border-radius: 12px; padding: 14px 16px;
  border-top: 4px solid var(--c, {ACCENT}); }}
.wr-card .v {{ font-size: 34px; font-weight: 800; letter-spacing:-.02em; color: var(--c, {ACCENT});
  line-height:1.1; }}
.wr-card .v small {{ font-size: 15px; font-weight:600; color:{MUTED}; margin-left:3px; }}
.wr-card .l {{ font-size: 14px; color:{INK}; margin-top: 6px; line-height:1.35; }}
.wr-card .l b {{ color:{INK}; }}
.wr-card .s {{ font-size: 11.5px; color:{MUTED}; margin-top: 8px; }}

/* pipeline strip */
.wr-pipe {{ display:flex; align-items:stretch; gap:0; margin: 6px 0; }}
.wr-stage {{ flex:1; background:#fff; border:1px solid {LINE}; border-radius:12px; padding:12px 14px;
  text-align:center; }}
.wr-stage .n {{ font-size:13px; color:{MUTED}; text-transform:uppercase; letter-spacing:.06em; }}
.wr-stage .t {{ font-size:24px; font-weight:800; color:{INK}; margin-top:4px; }}
.wr-stage.hot {{ border:2px solid {ACCENT}; background:#eef5fd; }}
.wr-stage.hot .t {{ color:{ACCENT}; }}
.wr-arrow {{ align-self:center; padding: 0 8px; font-size: 22px; color:{MUTED}; }}

/* passages */
.wr-pass {{ background:#fff; border:1px solid {LINE}; border-radius:10px; padding:10px 14px; margin-bottom:8px; }}
.wr-pass .h {{ display:flex; justify-content:space-between; gap:10px; font-weight:700; color:{INK}; font-size:14px; }}
.wr-pass .b {{ font-size: 13.5px; color:#3b3a36; margin-top:6px; line-height:1.45; }}
.wr-pass.miss {{ border-color:#f3b8a0; background:#fff6f2; }}
.wr-pass.hit .mark {{ color:{GOOD}; }}
.wr-pass.miss .mark {{ color:{WARN}; }}
.wr-sim {{ height:6px; background:{LINE}; border-radius:3px; margin-top:8px; overflow:hidden; }}
.wr-sim > div {{ height:100%; background:{ACCENT}; }}
.wr-answer {{ background:#fff; border:1px solid {LINE}; border-left:4px solid {ACCENT}; border-radius:10px;
  padding:14px 16px; font-size:17px; line-height:1.5; color:{INK}; }}
.wr-answer .q {{ font-size:13px; color:{MUTED}; margin-bottom:6px; }}
.wr-big {{ font-size: 15px; color:{INK}; }}
.wr-big b {{ font-size: 26px; color:{ACCENT}; }}

/* syllabus + step-through */
.wr-units {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:12px; }}
.wr-unit {{ background:#fff; border:1px solid {LINE}; border-radius:12px; padding:12px 14px; }}
.wr-unit .u {{ font-size:12px; font-weight:700; color:{ACCENT}; text-transform:uppercase; letter-spacing:.06em; }}
.wr-unit .t {{ font-size:15px; font-weight:700; color:{INK}; margin:4px 0; }}
.wr-unit .d {{ font-size:13px; color:#3b3a36; line-height:1.45; }}
.wr-step {{ font-size:15px; line-height:1.55; color:{INK}; }}
.wr-step h3 {{ margin: 0 0 6px; font-size:18px; }}
.wr-guide li {{ margin: 3px 0; font-size:14.5px; }}
.wr-table {{ border-collapse: collapse; width: 100%; font-size: 14px; margin: 6px 0 2px; }}
.wr-table th, .wr-table td {{ padding: 6px 10px; border-bottom: 1px solid {LINE}; text-align: right; }}
.wr-table th:first-child, .wr-table td:first-child {{ text-align: left; }}
.wr-table th {{ color: {MUTED}; font-weight: 600; font-size: 12.5px; }}
.wr-table td.best {{ font-weight: 700; color: {GOOD}; }}
.wr-table td small {{ color: {MUTED}; font-weight: 400; }}

/* ---------- live-demo refresh: projector type, motion, GPU stage panels ---------- */
.gradio-container {{ font-size: 16px; }}
button[role="tab"] {{ font-size: 15.5px !important; font-weight: 600 !important; }}
.wr-caption {{ font-size: 16px; }}
.wr-card .v {{ font-size: 38px; }}
.wr-card {{ transition: transform .15s ease, box-shadow .15s ease; }}
.wr-card:hover {{ transform: translateY(-2px); box-shadow: 0 6px 18px rgba(19,41,75,.10); }}

/* everything that arrives slides in, cards and passages one after another */
@keyframes wr-in {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
.wr-card, .wr-pass, .wr-answer, .wr-ok, .wr-stage, .wr-checks tr {{ animation: wr-in .45s ease both; }}
.wr-cards > :nth-child(2), .wr-pass:nth-child(2) {{ animation-delay: .08s; }}
.wr-cards > :nth-child(3), .wr-pass:nth-child(3) {{ animation-delay: .16s; }}
.wr-cards > :nth-child(4), .wr-pass:nth-child(4) {{ animation-delay: .24s; }}
.wr-cards > :nth-child(5), .wr-pass:nth-child(5) {{ animation-delay: .32s; }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}

/* dark "GPU stage" panels that hold the animated widgets */
.wr-stagepanel {{ position: relative; border-radius: 14px; padding: 14px 16px; color: #e6edf7;
  background: radial-gradient(120% 140% at 0% 0%, #1d3a66 0%, #0f1f38 55%, #0a1526 100%);
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.06); }}
.wr-stagepanel .wr-note {{ color: #9fb3cf; }}
.wr-replay {{ position: absolute; top: 10px; right: 12px; font-size: 11.5px; letter-spacing: .04em;
  color: #9fb3cf; border: 1px solid rgba(159,179,207,.35); border-radius: 999px; padding: 2px 9px; }}
.wr-pulse-head {{ display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap; }}
.wr-pulse-v {{ font-size: 40px; font-weight: 800; color: #5eead4; letter-spacing: -.02em; }}
.wr-pulse-u {{ font-size: 16px; color: #9fb3cf; }}
.wr-pulse-l {{ flex-basis: 100%; font-size: 14px; color: #cfdaea; }}

/* live search pipeline (Ask tab) */
.wr-answer.static {{ animation: none; }}
.wr-w-pipeline {{ padding-top: 32px !important; }}
.wr-pl {{ display: flex; align-items: stretch; gap: 0; }}
.wr-pl-s {{ flex: 1; min-width: 0; border-radius: 12px; padding: 12px 14px; text-align: center;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.10); transition: all .3s ease; }}
.wr-pl-s .n {{ font-size: 12.5px; text-transform: uppercase; letter-spacing: .08em; color: #9fb3cf; }}
.wr-pl-s .t {{ font-size: 28px; font-weight: 800; color: #e6edf7; margin-top: 4px; font-variant-numeric: tabular-nums; }}
.wr-pl-s .d {{ font-size: 12.5px; color: #9fb3cf; margin-top: 4px; min-height: 18px; }}
.wr-pl-s.wait {{ opacity: .45; }}
.wr-pl-s.active {{ border-color: #5eead4; box-shadow: 0 0 0 0 rgba(94,234,212,.5); animation: wr-glow 1.1s ease-in-out infinite; }}
.wr-pl-s.done {{ border-color: rgba(94,234,212,.45); }}
.wr-pl-s.done .t {{ color: #5eead4; }}
.wr-pl-s.gpu.done {{ background: rgba(94,234,212,.10); }}
.wr-pl-s.just {{ animation: wr-pop .5s ease; }}
@keyframes wr-glow {{ 50% {{ box-shadow: 0 0 18px 2px rgba(94,234,212,.35); }} }}
@keyframes wr-pop {{ 0% {{ transform: scale(.96); }} 60% {{ transform: scale(1.04); }} 100% {{ transform: none; }} }}
.wr-pl-c {{ flex: 0 0 34px; align-self: center; height: 2px; background: rgba(255,255,255,.15); position: relative; }}
.wr-pl-c.done {{ background: rgba(94,234,212,.6); }}
.wr-pl-c.flow i {{ position: absolute; top: -4px; width: 10px; height: 10px; border-radius: 50%; background: #5eead4;
  box-shadow: 0 0 10px #5eead4; animation: wr-flow .8s linear infinite; }}
@keyframes wr-flow {{ from {{ left: -5px; }} to {{ left: 29px; }} }}
.wr-pl-split {{ margin-top: 14px; opacity: 0; transition: opacity .4s ease; }}
.wr-pl-split.show {{ opacity: 1; }}
.wr-pl-split .bar {{ display: flex; height: 14px; border-radius: 7px; overflow: hidden; background: rgba(255,255,255,.08); }}
.wr-pl-split .seg {{ width: 0; transition: width 1s cubic-bezier(.2,.7,.2,1); }}
.wr-pl-split.show .seg {{ width: var(--w); }}
.wr-pl-split .s0 {{ background: #8aa4c8; }}
.wr-pl-split .s1 {{ background: #5eead4; box-shadow: 0 0 10px #5eead4; }}
.wr-pl-split .s2 {{ background: #3b6fb6; }}
.wr-pl-split .lbl {{ font-size: 14px; color: #cfdaea; margin-top: 8px; }}
@media (max-width: 800px) {{ .wr-pl {{ flex-direction: column; }} .wr-pl-c {{ display: none; }} }}

/* replay / speed controls on animated widgets */
.wr-ctrl {{ display: flex; align-items: center; gap: 6px; margin-bottom: 6px; font-size: 12px; color: #9fb3cf; }}
.wr-ctrl button {{ background: rgba(255,255,255,.06); color: #e6edf7; border: 1px solid rgba(255,255,255,.18);
  border-radius: 999px; padding: 2px 10px; font-size: 12px; cursor: pointer; }}
.wr-ctrl button:hover {{ background: rgba(94,234,212,.15); }}
.wr-ctrl button.on {{ border-color: #5eead4; color: #5eead4; }}
.wr-ctrl span {{ margin-left: 8px; }}

/* SM timeline player scrubber */
.wr-scrub {{ width: 100%; accent-color: #5eead4; margin-top: 6px; }}

/* benchmark race */
.wr-race .row {{ display: grid; grid-template-columns: 210px 1fr; align-items: center; gap: 10px; margin: 7px 0; }}
.wr-race .nm {{ font-size: 14px; color: #cfdaea; text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.wr-race .ours .nm {{ color: #ffffff; font-weight: 700; }}
.wr-race .tr {{ position: relative; height: 30px; }}
.wr-race .fill {{ height: 100%; width: var(--w); border-radius: 6px; background: var(--c);
  box-shadow: 0 0 14px color-mix(in srgb, var(--c) 55%, transparent); }}
.wr-race .new .fill {{ animation: wr-grow 1s cubic-bezier(.2,.7,.2,1) both; }}
@keyframes wr-grow {{ from {{ width: 0; }} }}
.wr-race .val {{ position: absolute; left: 8px; top: 50%; transform: translateY(-50%); font-size: 13px; color: #ffffff;
  font-weight: 600; white-space: nowrap; text-shadow: 0 1px 3px rgba(0,0,0,.85), 0 0 8px rgba(0,0,0,.6); }}
.wr-race .val b {{ font-size: 15px; color: #ffffff !important; font-weight: 800; }}
.wr-race .win .fill {{ outline: 2px solid #fbbf24; outline-offset: 2px; }}
.wr-race-foot, .wr-race-empty {{ font-size: 12.5px; color: #9fb3cf; margin-top: 8px; }}
.wr-race-empty {{ font-size: 15px; padding: 24px 6px; }}

/* "the GPU is working" placeholder while a handler runs */
@keyframes wr-shimmer {{ from {{ background-position: -400px 0; }} to {{ background-position: 400px 0; }} }}
.wr-working {{ display: flex; align-items: center; gap: 12px; padding: 16px 18px; border-radius: 12px;
  font-size: 15px; color: {INK}; border: 1px solid {LINE};
  background: linear-gradient(90deg, #f1f5fb 0%, #dfeafa 50%, #f1f5fb 100%); background-size: 800px 100%;
  animation: wr-shimmer 1.2s linear infinite; }}
.wr-working::before {{ content: ""; width: 14px; height: 14px; border-radius: 50%; background: {ACCENT};
  box-shadow: 0 0 0 0 rgba(42,120,214,.6); animation: wr-ping 1s ease-out infinite; }}
@keyframes wr-ping {{ to {{ box-shadow: 0 0 0 12px rgba(42,120,214,0); }} }}

/* example-question chips */
.wr-chips {{ gap: 8px !important; flex-wrap: wrap !important; }}
.wr-chip {{ flex: 0 0 auto !important; min-width: 0 !important; border-radius: 999px !important;
  font-size: 13.5px !important; padding: 4px 14px !important; background: #eef5fd !important;
  color: #1d4f91 !important; border: 1px solid #cfe0f6 !important; }}
.wr-chip:hover {{ background: #dbeafb !important; }}
"""


# Always light (projectors, and our cards use dark text): Gradio follows the OS theme unless the
# page is opened with ?__theme=light, so redirect once on load.
FORCE_LIGHT_JS = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.href);
  }
}"""


def working(text: str = "The GPU is working…") -> str:
    """Placeholder shown while a live handler runs (handlers yield it first)."""
    return f'<div class="wr-working">{esc(text)}</div>'


def esc(s) -> str:
    return html.escape(str(s))


def header(mode_live: bool, detail: str) -> str:
    cls, label = ("live", f"LIVE · {detail}") if mode_live else ("offline", f"OFFLINE replay · {detail}")
    return (f'<div class="wr-header"><div><h1>WarpRAG Performance Lab</h1>'
            f'<p>GPU vector search for retrieval-augmented generation, written from scratch in CUDA C++</p></div>'
            f'<span class="wr-badge {cls}">{esc(label)}</span></div>')


def caption(text: str) -> str:
    """One-sentence 'what you're seeing' line. `text` may contain <b> for emphasis."""
    return f'<div class="wr-caption">{text}</div>'


def takeaway(text: str) -> str:
    return f'<div class="wr-takeaway">{text}</div>'


def note(text: str) -> str:
    return f'<div class="wr-note">{text}</div>'


def stat_card(value: str, label: str, source: str = "", color: str = ACCENT, unit: str = "") -> str:
    u = f"<small>{esc(unit)}</small>" if unit else ""
    s = f'<div class="s">{esc(source)}</div>' if source else ""
    return (f'<div class="wr-card" style="--c:{color}"><div class="v">{esc(value)}{u}</div>'
            f'<div class="l">{label}</div>{s}</div>')


def cards(items: list[str], cols: int | None = None) -> str:
    cls = "wr-cards three" if cols == 3 else "wr-cards"
    return f'<div class="{cls}">' + "".join(items) + "</div>"


def pipeline(stages: list[tuple[str, str]], hot: int | None = None) -> str:
    """stages: [(name, time text)]; `hot` highlights one stage (the GPU search)."""
    parts = []
    for i, (name, t) in enumerate(stages):
        if i:
            parts.append('<div class="wr-arrow">→</div>')
        cls = "wr-stage hot" if i == hot else "wr-stage"
        parts.append(f'<div class="{cls}"><div class="n">{esc(name)}</div><div class="t">{esc(t)}</div></div>')
    return '<div class="wr-pipe">' + "".join(parts) + "</div>"


def fmt_ms(ms: float) -> str:
    if ms is None:
        return "–"
    if ms < 1:
        return f"{ms:.2f} ms"
    if ms < 100:
        return f"{ms:.1f} ms"
    return f"{ms:,.0f} ms"


def passages_html(passages: list[dict], exact_ids: set | None = None, show_rank: bool = True) -> str:
    """Passage cards; with exact_ids, mark each one found (✓) or not in the exact top-k (✗)."""
    if not passages:
        return note("No passages.")
    sims = [1.0 / (1.0 + max(p.get("distance", 0.0), 0.0)) for p in passages]
    out = []
    for i, (p, sim) in enumerate(zip(passages, sims), 1):
        cls, mark = "wr-pass", ""
        if exact_ids is not None:
            hit = p.get("id") in exact_ids
            cls += " hit" if hit else " miss"
            mark = ('<span class="mark">✓ also in exact top-k</span>' if hit
                    else '<span class="mark">✗ not in exact top-k</span>')
        rank = f"[{i}] " if show_rank else ""
        text = p.get("text", "")
        text = text if len(text) <= 360 else text[:360].rsplit(" ", 1)[0] + " …"
        where = f'{esc(p["where"])} · ' if p.get("where") else ""
        out.append(f'<div class="{cls}"><div class="h"><span>{rank}{esc(p.get("title", ""))}</span>{mark}'
                   f'<span class="wr-note">{where}distance {p.get("distance", 0):.3f}</span></div>'
                   f'<div class="b">{esc(text)}</div>'
                   f'<div class="wr-sim"><div style="width:{100 * sim:.0f}%"></div></div></div>')
    return "".join(out)


def cited(answer: str, n_sources: int) -> set[int]:
    """Source numbers the answer cites as [n] (only 1..n_sources)."""
    import re
    return {int(m) for m in re.findall(r"\[(\d+)\]", answer or "") if 1 <= int(m) <= n_sources}


def answer_html(question: str, answer: str, sources: list[dict] | None = None, extra_cls: str = "") -> str:
    """The answer card. With sources (the retrieved passages, in prompt order), citations [n] are
    highlighted and a numbered source list follows; the cited sources are marked."""
    import re
    body = esc(answer)
    src = ""
    if sources:
        used = cited(answer, len(sources))
        body = re.sub(r"\[(\d+)\]", lambda m: (f'<span class="wr-cite">[{m.group(1)}]</span>'
                                                 if 1 <= int(m.group(1)) <= len(sources) else m.group(0)), body)
        items = "".join(f'<li class="{"used" if i in used else ""}">[{i}] {esc(p.get("title", ""))}</li>'
                        for i, p in enumerate(sources, 1))
        src = f'<ol class="wr-sources">{items}</ol>'
    cls = f"wr-answer {extra_cls}".strip()
    return f'<div class="{cls}"><div class="q">Q: {esc(question)}</div>{body}{src}</div>'
