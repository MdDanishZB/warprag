"""Hand-drawn SVG explainers: the fused distance + top-k kernel step by step, and the
chunked scan idea. Plain strings, no dependencies, so they render anywhere (offline too)."""
from __future__ import annotations

from app.theme import ACCENT, GOOD, INK, LINE, MUTED, WARN, esc

W, H = 900, 300
LIGHT = "#cfe3f8"
DARK = "#0b2f63"


def _r(x, y, w, h, fill="#fff", stroke=LINE, rx=6, sw=1.5, op=1.0):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" opacity="{op}"/>')


def _t(x, y, s, size=13, fill=INK, anchor="middle", weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" font-family="Inter, sans-serif">{esc(s)}</text>')


def _arrow(x1, y1, x2, y2, color=MUTED, sw=2, dash=""):
    """Line with a triangular head drawn as a polygon (Gradio strips SVG <marker> definitions)."""
    import math

    d = f' stroke-dasharray="{dash}"' if dash else ""
    ang = math.atan2(y2 - y1, x2 - x1)
    hl, hw = 9 + sw, 4.5 + sw / 2
    bx, by = x2 - hl * math.cos(ang), y2 - hl * math.sin(ang)
    px, py = -math.sin(ang) * hw, math.cos(ang) * hw
    head = f"{x2:.1f},{y2:.1f} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}"
    return (f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>'
            f'<polygon points="{head}" fill="{color}"/>')


def _svg(body: str, h: int = H) -> str:
    return (f'<svg viewBox="0 0 {W} {h}" width="100%" style="max-width:{W}px;background:#fff;border:1px solid {LINE};'
            f'border-radius:12px" xmlns="http://www.w3.org/2000/svg">{body}</svg>')


def _db(x, y, rows=10, hi=None, label="database vectors (GPU memory, 512 MB)"):
    out = [_t(x + 90, y - 10, label, 12, MUTED)]
    for i in range(rows):
        f = ACCENT if hi and hi[0] <= i < hi[1] else LIGHT
        out.append(_r(x, y + i * 18, 180, 14, f, "none", 3))
    out.append(_t(x + 90, y + rows * 18 + 14, "⋮ 1,000,000 rows × 128 floats", 12, MUTED))
    return "".join(out)


def _tile(x, y, label="shared-memory tile (32 rows)", fill=ACCENT):
    out = [_r(x, y, 170, 130, "#eef5fd", ACCENT, 10, 2), _t(x + 85, y - 10, label, 12, ACCENT, weight=600)]
    for i in range(6):
        out.append(_r(x + 12, y + 12 + i * 19, 146, 13, fill, "none", 3))
    return "".join(out)


def _query(x, y):
    return _r(x, y, 170, 26, "#fff7e6", "#eda100", 8, 2) + _t(x + 85, y + 18, "query vector (registers)", 12, "#9a6700", weight=600)


def _lanes(x, y, n=8, filled=3, label="each lane keeps its own best-k list (registers)"):
    out = [_t(x + n * 26 / 2, y - 10, label, 12, MUTED)]
    for i in range(n):
        for j in range(4):
            f = GOOD if j < filled else "#f1f1ee"
            out.append(_r(x + i * 26, y + j * 16, 20, 12, f, "none", 2))
        out.append(_t(x + i * 26 + 10, y + 82, f"L{i}", 10, MUTED))
    return "".join(out)


# filled in by the dashboard from the saved results (never hard-coded)
MEASURED = {"fused": "Measured on SIFT1M: see the Benchmark race tab"}


def set_measured(fused_speedup_b1: float | None) -> None:
    if fused_speedup_b1:
        MEASURED["fused"] = f"Measured on SIFT1M, batch 1: fused {fused_speedup_b1:.2f}× faster than two-step"


STEPS = [
    ("Why fuse?",
     "A two-step search writes every distance to GPU memory, then reads them all back to pick the top-k. "
     "At one query that extra traffic and the second kernel launch dominate. The fused kernel computes a "
     "distance and immediately decides whether it is in the top-k, so the distances never leave the chip.",
     "Unit I · memory-bound estimate, roofline",
     lambda: _svg(
         _t(225, 28, "Two-step (Phase 1)", 15, INK, weight=700) + _t(675, 28, "Fused (Phase 2)", 15, ACCENT, weight=700)
         + _r(40, 50, 150, 40, LIGHT, "none") + _t(115, 75, "1. distance kernel", 12)
         + _arrow(190, 70, 250, 70) + _r(250, 45, 160, 50, "#fde8e1", WARN, 8, 2)
         + _t(330, 66, "distance matrix", 12, WARN, weight=600) + _t(330, 82, "written to DRAM", 11, WARN)
         + _arrow(330, 95, 330, 140) + _r(250, 140, 160, 40, LIGHT, "none") + _t(330, 165, "2. top-k kernel", 12)
         + _arrow(250, 160, 190, 160) + _r(40, 140, 150, 40, "#e3f5ec", GOOD) + _t(115, 165, "top-k ids", 12, GOOD)
         + _t(225, 225, "2 launches · distances go out to memory and back", 12, MUTED)
         + _r(500, 60, 340, 110, "#eef5fd", ACCENT, 12, 2)
         + _t(670, 92, "one kernel: distance → keep if in top-k", 13, ACCENT, weight=600)
         + _t(670, 118, "distances stay in registers", 12, INK) + _t(670, 140, "never written to DRAM", 12, INK)
         + _arrow(670, 170, 670, 205) + _r(595, 205, 150, 36, "#e3f5ec", GOOD) + _t(670, 228, "top-k ids", 12, GOOD)
         + _t(450, 285, MEASURED["fused"], 13, INK, weight=600))),
    ("1 · Stage a tile in shared memory",
     "The block loads 32 database rows at a time into fast on-chip shared memory, with neighbouring threads "
     "reading neighbouring addresses (coalesced). Every warp then reuses the tile instead of going back to DRAM.",
     "Unit III · memory hierarchy, coalescing, __syncthreads()",
     lambda: _svg(_db(40, 55, hi=(2, 4)) + _arrow(230, 100, 330, 100, ACCENT, 3)
                  + _t(280, 90, "coalesced", 11, ACCENT) + _tile(340, 60)
                  + _query(560, 60) + _t(645, 125, "the query is read once", 12, MUTED)
                  + _t(645, 143, "and kept in registers", 12, MUTED))),
    ("2 · Every thread computes distances",
     "8 warps × 32 threads work on the tile at once. Each thread takes one database row and computes "
     "‖x‖² − 2·q·x (the ‖q‖² term is the same for every row, so it is added once at the end).",
     "Unit III · SIMT, warps, data parallelism",
     lambda: _svg(_tile(40, 60, "shared-memory tile")
                  + "".join(_arrow(212, 80 + i * 19, 330, 80 + i * 19, MUTED, 1.4) for i in range(6))
                  + "".join(_r(340, 70 + i * 19, 210, 13, "#fff", ACCENT, 3, 1.2) + _t(445, 80 + i * 19,
                            f"thread {i}: d = ‖x‖² − 2·q·x", 10.5, INK) for i in range(6))
                  + _t(445, 200, "256 threads → 256 distances per step", 12, MUTED)
                  + _query(600, 60) + _arrow(600, 73, 552, 85, "#eda100", 2, "4 3"))),
    ("3 · Each lane keeps a tiny top-k list",
     "A thread keeps the best k distances it has seen in registers, sorted. A new distance that is worse "
     "than its current k-th best is thrown away immediately: after the first few tiles almost everything is "
     "rejected with a single comparison.",
     "Unit III · registers, branch-light inner loop",
     lambda: _svg(_t(140, 40, "new distance d", 13, INK, weight=600) + _r(80, 52, 120, 30, "#fff", ACCENT, 6, 2)
                  + _t(140, 72, "d = 0.73", 13, ACCENT, weight=600)
                  + _arrow(200, 67, 300, 67) + _t(250, 58, "d < worst?", 11, MUTED)
                  + _lanes(310, 60, 8, 3) + _arrow(140, 82, 140, 160, WARN, 2, "4 3")
                  + _t(140, 180, "no → discard (1 comparison)", 12, WARN, weight=600)
                  + _t(560, 200, "yes → insert in sorted order, drop the worst", 12, GOOD, weight=600))),
    ("4 · Merge with warp shuffles",
     "When the scan ends, the 32 lane lists in a warp are merged without touching memory: lanes swap values "
     "through registers with __shfl_xor_sync in a butterfly (5 rounds for 32 lanes). Then the 8 warp results "
     "are merged once in shared memory and the block writes its k best ids.",
     "Unit II · warp shuffles (lane communication), synchronization",
     lambda: _svg("".join(_r(60 + i * 95, 60, 70, 28, LIGHT, "none", 6) + _t(95 + i * 95, 79, f"lane {i}", 11)
                          for i in range(8))
                  + "".join(_arrow(95 + i * 95, 88, 95 + (i ^ 1) * 95 + (10 if i % 2 == 0 else -10), 130, ACCENT, 1.5)
                            for i in range(8))
                  + _t(450, 150, "round 1: swap with neighbour (xor 1) · round 2: xor 2 · … · round 5: xor 16", 12, ACCENT)
                  + _r(330, 180, 240, 40, "#e3f5ec", GOOD, 8, 2) + _t(450, 205, "warp's top-k (in registers)", 12, GOOD, weight=600)
                  + _arrow(450, 220, 450, 255) + _t(450, 275, "8 warps → merged in shared memory → k results written", 12, MUTED))),
]


def fused_step(i: int) -> str:
    i = max(0, min(i, len(STEPS) - 1))
    title, text, unit, svg = STEPS[i]
    dots = "".join(f'<span style="color:{ACCENT if j == i else LINE};font-size:18px">●</span>' for j in range(len(STEPS)))
    return (f'<div class="wr-step"><h3>{esc(title)}</h3>{svg()}<p style="margin-top:10px">{esc(text)}</p>'
            f'<p><span class="wr-badge-unit" style="font-size:12px;font-weight:700;color:{ACCENT};'
            f'text-transform:uppercase;letter-spacing:.05em">{esc(unit)}</span></p>'
            f'<div style="text-align:center">{dots}</div></div>')


def chunking_idea() -> str:
    """Three IVF lists of very different sizes: one block each (naive) vs equal chunks."""
    sizes = [7, 3, 1]  # in chunk units
    u = 52
    body = [_t(220, 26, "Naive: one block per list", 14, INK, weight=700),
            _t(680, 26, "Chunked: cut lists into equal pieces", 14, GOOD, weight=700)]
    for i, s in enumerate(sizes):
        body.append(_t(28, 62 + i * 42, f"SM {i}", 11, MUTED, "start"))
        body.append(_r(70, 48 + i * 42, s * u, 26, DARK if s > 4 else ACCENT, "none", 5))
        label = f"list {chr(65 + i)}: {s} units" if s > 2 else chr(65 + i)
        body.append(_t(70 + s * u / 2, 66 + i * 42, label, 11, "#fff", weight=600))
    body.append(f'<line x1="{70 + 7 * u}" y1="40" x2="{70 + 7 * u}" y2="176" stroke="{WARN}" stroke-width="2" stroke-dasharray="5 4"/>')
    body.append(_t(70 + 7 * u, 196, "finishes at 7 units; 2 SMs idle most of the time", 11, WARN))
    chunks = [(c, k) for c, s in zip("ABC", sizes) for k in range(s)]
    lane_t = [0, 0, 0]
    for c, _ in chunks:
        i = lane_t.index(min(lane_t))
        x = 520 + lane_t[i] * u * 0.95
        body.append(_r(x, 48 + i * 42, u * 0.95 - 3, 26, DARK if c == "A" else ACCENT if c == "B" else "#6aa6e6", "none", 4))
        body.append(_t(x + u * 0.45, 66 + i * 42, c, 11, "#fff", weight=600))
        lane_t[i] += 1
    end = 520 + max(lane_t) * u * 0.95
    body.append(f'<line x1="{end}" y1="40" x2="{end}" y2="176" stroke="{GOOD}" stroke-width="2" stroke-dasharray="5 4"/>')
    body.append(_t(end, 196, f"finishes at {max(lane_t)} units; every SM busy", 11, GOOD))
    return _svg("".join(body), 215)
