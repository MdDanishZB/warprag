"""Animated widgets for the live dashboard: a gr.HTML that replays real measurements with JavaScript.

    w = widget("pulse", height=120)              # in a gr.Blocks
    handler returns payload({...})                 # JSON string; the widget re-animates on every new value

The renderers live in app/static/warprag.js, injected once with head() through demo.launch(head=...). Python
only builds data (payload builders below and in later phases), so everything here is tested without a browser
or a GPU. Gradio 6: gr.HTML's js_on_load gets `element`, `props` and `watch('value', fn)`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
KINDS = ("pulse", "pipeline", "decision", "map", "smplayer", "race", "crowd")


def head() -> str:
    """<script> with the shared renderers, for demo.launch(head=...)."""
    return f"<script>\n{(STATIC / 'warprag.js').read_text()}\n</script>"


def _clean(x):
    """JSON-safe: numpy scalars/arrays -> Python, NaN/inf -> None."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def payload(data: dict | None) -> str:
    """Compact JSON for a widget value ('' = nothing to draw yet)."""
    return "" if data is None else json.dumps(_clean(data), separators=(",", ":"))


def js_on_load(kind: str) -> str:
    """Re-render whenever Python sends a new value; wait for the shared script if it is still loading."""
    return (f"const go = () => {{ if (!props.value) return; "
            f"if (!window.WarpRAG) return setTimeout(go, 50); "
            f"window.WarpRAG.render('{kind}', element, JSON.parse(props.value)); }}; "
            f"watch('value', go); go();")


def widget(kind: str, height: int = 240, value: dict | None = None, dark: bool = True, **kw):
    """A gr.HTML that animates `kind` (a renderer in warprag.js) from its JSON value."""
    import gradio as gr

    if kind not in KINDS:
        raise ValueError(f"unknown widget kind {kind!r}; known: {KINDS}")
    cls = "wr-widget wr-stagepanel" if dark else "wr-widget"
    template = f'<div class="{cls} wr-w-{kind}" style="min-height:{int(height)}px"></div>'
    return gr.HTML(value=payload(value), html_template=template, js_on_load=js_on_load(kind),
                   min_height=height, **kw)


# ---------------------------------------------------------------- payload builders
def pulse_payload(label: str, value: float, unit: str = "", bars=None, decimals: int = 0,
                  names=None, highlight: int | None = None) -> dict:
    """A number that counts up over labelled bars that grow (e.g. both engines' q/s, the one used highlighted)."""
    bars = [float(b) for b in (bars or [])]
    top = max(bars) if bars else 1.0
    return {"label": label, "value": float(value), "unit": unit, "decimals": int(decimals),
            "bars": [b / top if top else 0.0 for b in bars], "names": list(names or []), "highlight": highlight}


# ---------------------------------------------------------------- Ask tab: the live search pipeline
STAGE = {"start": 0, "embed": 1, "search": 2, "token": 3, "done": 4}


def ask_state(state: dict | None, event: dict) -> dict:
    """Fold one LiveLab.ask_stream event into the Ask tab's state (pure: the handler keeps the state)."""
    s = dict(state or {"stage": 0, "embed_ms": None, "search_ms": None, "generate_ms": None, "answer": ""})
    st = event.get("stage", "start")
    s["stage"] = max(s["stage"], STAGE[st])
    for k in ("embed_ms", "search_ms", "generate_ms", "passages", "inspect", "n_passages", "engine", "replayed"):
        if k in event:
            s[k] = event[k]
    if st == "token":
        s["answer"] = event["text"]
    elif st == "done":
        s["answer"] = event["answer"]
        s["gen_off"] = not event.get("generate_ms")
    return s


PIPELINE_IDLE = {"stage": -1}  # the Ask tab before the first question: every stage waiting


def pipeline_payload(s: dict, engine_label: str = "", llm: str = "") -> dict:
    """Pipeline widget data: which stages are done, their real times, and what the GPU stage found."""
    ins = s.get("inspect") or {}
    groups = [ins["groups_scanned"], ins["groups_total"]] if ins.get("groups_scanned") else None
    found = [ins["found"], ins["k"]] if "found" in ins else None
    return {"stage": s.get("stage", 0), "embed_ms": s.get("embed_ms"), "search_ms": s.get("search_ms"),
            "generate_ms": s.get("generate_ms"), "n_passages": s.get("n_passages") or 0,
            "engine": engine_label, "groups": groups, "found": found,
            "words": len((s.get("answer") or "").split()), "gen_off": bool(s.get("gen_off")),
            "replayed": bool(s.get("replayed")), "llm": llm}


# ---------------------------------------------------------------- Try adaptive search: decision + map
def decision_payload(x: dict) -> dict:
    """The adaptive decision for one question (app.explain.build + LiveLab.explain), for the slow-motion replay."""
    return {"P": x["P"], "p1": x["p1"], "m": x["m_kernel"], "oracle": x["m_oracle"], "beyond": x["oracle_beyond"],
            "nprobe": x["plain_nprobe"], "sizes": x["sizes"], "pred": x["pred"], "true": x["true"],
            "score": x["score"], "va": x["vectors_adaptive"], "vp": x["vectors_plain"], "saved": x["vectors_saved"],
            "rec_a": x["recall_adaptive"], "rec_p": x["recall_plain"], "k": x["k"], "match": x["decision_matches"],
            "lam": x["lam"], "ms": x.get("lat_adaptive_ms")}


def map_payload(background: dict | None, query: dict | None) -> dict | None:
    """Background islands + one question on them; None when there is no map to draw."""
    if not background:
        return None
    return {"bg": background, "q": query}


# ---------------------------------------------------------------- Inside the GPU: SM timeline playback
def _blocks(df) -> list:
    """[smid, start_us, end_us, ...] flattened, times to 0.1 µs (a few thousand blocks: tens of KB)."""
    out = []
    for sm, a, b in zip(df["smid"].to_numpy(), df["start_us"].to_numpy(), df["end_us"].to_numpy()):
        out += [int(sm), round(float(a), 1), round(float(b), 1)]
    return out


def timeline_payload(naive, chunked, where: str = "", sms: int = 40) -> dict:
    """Both scans' real per-block SM timestamps (instrument/timeline.to_frame) plus their summaries."""
    from instrument.timeline import summary

    def one(df, name):
        s = summary(df, sms)
        return {"name": name, "b": _blocks(df), "span": s["span_us"], "busy": s["sm_busy_frac"],
                "tail": s["tail_frac"], "t90": s["span_us"] - s["tail_us"], "blocks": s["blocks"]}
    return {"sms": sms, "where": where, "runs": [one(naive, "naive: one block per list"),
                                                 one(chunked, "chunked: equal pieces (ours)")]}


# ---------------------------------------------------------------- Benchmark race: animated bars
def race_payload(rows: list[dict], metric: str, total: int | None, done: bool = False) -> dict:
    """Race rows so far. metric 'qps' (higher wins) or 'lat_p50_ms' (lower wins)."""
    from app import charts as C

    out = []
    for r in rows:
        v = r.get(metric)
        if v is None:
            continue
        rec = r.get("recall10")
        out.append({"name": C.pretty(r["method"]), "method": r["method"], "v": float(v),
                    "recall": None if rec is None or rec != rec else float(rec), "ours": C.is_ours(r["method"]),
                    "color": C.color(r["method"])})
    return {"metric": metric, "higher": metric == "qps", "rows": out, "total": total, "done": bool(done)}


# ---------------------------------------------------------------- Many users: the crowd and the router
CROWD_DOTS = 360  # most dots drawn; above this, one dot stands for several users


def crowd_payload(x: dict) -> dict:
    """One crowd run (LiveLab.crowd / Replay.crowd): who was served, which engine the router picked, and both
    engines' measured batch times on the same batch."""
    from app.router import LABEL

    res = x["results"]
    per = max(1, -(-int(x["n"]) // CROWD_DOTS))  # ceil: users per dot
    eng = {e: {"label": LABEL[e], "ms": float(v["batch_ms"]), "qps": float(v["qps"]),
               "recall": None if v.get("recall10") is None else float(v["recall10"])} for e, v in res.items()}
    return {"n": int(x["n"]), "dots": -(-int(x["n"]) // per), "per_dot": per, "used": x["used"],
            "router": x["router"], "forced": x["mode"] != "auto", "engines": eng,
            "crossover": x.get("crossover"), "replayed": bool(x.get("replayed"))}
