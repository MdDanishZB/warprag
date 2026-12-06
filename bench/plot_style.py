"""One look for every WarpRAG figure.

Colour follows the method, never its rank, so a method keeps its colour in every
figure. The hues are the validated 8-slot categorical palette, assigned in fixed
order. CPU methods use dashed lines and FAISS uses square markers, so methods can
be told apart without colour (legend always shown).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"

METHOD_COLOR = {
    "warprag-fused": SLOTS[0],
    "warprag-twostep": SLOTS[1],
    "warprag-twostep-cublas": SLOTS[1],
    "warprag-ivf-chunked": SLOTS[2],
    "warprag-ivf-naive": SLOTS[3],
    "torch-flat-gpu": SLOTS[4],
    "faiss-flat-gpu": SLOTS[5],
    "faiss-ivf-gpu": SLOTS[5],
    "faiss-flat-cpu": SLOTS[6],
    "faiss-ivf-cpu": SLOTS[6],
    "numpy-flat-cpu": SLOTS[7],
}


def method_style(method: str) -> dict:
    style = {"color": METHOD_COLOR.get(method, INK_MUTED), "linewidth": 2, "markersize": 7,
             "marker": "s" if method.startswith("faiss") else "o",
             "linestyle": "--" if method.endswith("-cpu") or method.endswith("-cublas") else "-"}
    return style


def new_figure(width: float = 7.0, height: float = 4.5):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    style_axes(ax)
    return fig, ax


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def finish(fig, ax, title: str, xlabel: str, ylabel: str, legend: bool = True):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    return fig
