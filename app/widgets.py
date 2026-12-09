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
KINDS = ("pulse",)  # grows phase by phase: pipeline, decision, smplayer, race, crowd, map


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
