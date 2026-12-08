"""Phase 6: the dashboard's no-GPU parts (results loader, charts, offline replay, app build).

Runs with pytest on Kaggle, or as a plain script anywhere:  python3 tests/test_dashboard_cpu.py
Needs gradio and plotly; the tests are skipped (pytest) or reported as skipped (script) without them.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SIFT = ROOT / "results" / "sift1m"
RAG = ROOT / "results" / "rag"
HAVE_UI = all(importlib.util.find_spec(m) for m in ("plotly", "gradio"))
HAVE_SIFT = (SIFT / "fused_batch.csv").is_file()

try:  # under pytest: skip cleanly when the UI libraries or saved results are missing
    import pytest
    pytestmark = [pytest.mark.skipif(not HAVE_UI, reason="needs gradio and plotly"),
                  pytest.mark.skipif(not HAVE_SIFT, reason="needs results/sift1m (Phase 5 run)")]
except ImportError:
    pytest = None

NPROBES = [1, 2, 4, 8, 16, 32, 64]
QUESTION = "What causes the seasons on Earth?"


@contextmanager
def results_root(with_snapshot: bool):
    """A temporary WARPRAG_RESULTS holding the real SIFT1M results and, optionally, a tiny demo snapshot."""
    old = os.environ.get("WARPRAG_RESULTS")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "sift1m").symlink_to(SIFT, target_is_directory=True)
        if RAG.is_dir():
            (root / "rag").symlink_to(RAG, target_is_directory=True)
        if with_snapshot:
            _write_snapshot(root / "demo")
        os.environ["WARPRAG_RESULTS"] = str(root)
        try:
            yield root
        finally:
            if old is None:
                os.environ.pop("WARPRAG_RESULTS", None)
            else:
                os.environ["WARPRAG_RESULTS"] = old


def _passage(i: int, d: float) -> dict:
    return {"id": i, "title": f"Article {i}", "distance": d, "text": "Passage text. " * 5}


def _write_snapshot(demo: Path) -> None:
    """Smallest snapshot with the same shapes app/snapshot.py writes."""
    demo.mkdir(parents=True)
    exact = [_passage(i, 0.5 + 0.05 * i) for i in range(5)]
    by = {str(p): {"ivf": exact[:min(5, i + 1)] + [_passage(100 + j, 0.9) for j in range(4 - min(4, i))],
                   "search_ms": 0.2 + 0.01 * p, "recall": min(5, i + 1) / 5, "answer": f"answer {p}",
                   "generate_ms": 900.0} for i, p in enumerate(NPROBES)}
    engines = ["warprag-fused", "warprag-ivf"]
    files = {
        "quality_cache.json": {QUESTION: {"exact": exact, "by_nprobe": by}},
        "chat_cache.json": {QUESTION: {"answer": "Axial tilt [1].", "generate_ms": 950.0, "embed_ms": 8.0,
                                       "engines": {e: {"passages": exact, "search_ms": 1.4} for e in engines},
                                       "compare": [{"method": e, "search_ms": 1.4} for e in engines]}},
        "pipeline.json": {"embed_ms": 8.0, "search_ms": 1.4, "generate_ms": 950.0, "n_passages": 1000},
        "questions.json": {"created": "test", "gpu": "test GPU", "n_passages": 1000,
                           "questions": [{"question": QUESTION, "validated": True}]},
        "race.json": {"note": "test",
                      "throughput": [{"method": "numpy-flat-cpu", "qps": 100.0, "recall10": 1.0},
                                     {"method": "warprag-fused", "qps": 8000.0, "recall10": 1.0}],
                      "latency": [{"method": "numpy-flat-cpu", "lat_p50_ms": 40.0, "lat_p99_ms": 50.0},
                                  {"method": "warprag-fused", "lat_p50_ms": 0.5, "lat_p99_ms": 0.7}]},
    }
    for name, obj in files.items():
        (demo / name).write_text(json.dumps(obj))
    pd.DataFrame({"nprobe": NPROBES, "recall10": np.linspace(0.4, 1.0, 7), "search_ms": np.linspace(0.2, 0.6, 7),
                  "n_queries": 64}).to_csv(demo / "recall_curve.csv", index=False)
    for c in ("kmeans", "skewed"):
        for m in ("naive", "chunked"):
            (demo / f"timeline_live_{c}_{m}.csv").write_bytes((SIFT / f"timeline_{c}_{m}.csv").read_bytes())
        pd.DataFrame({"list": range(8), "size": [900, 50, 40, 30, 20, 10, 5, 5]}).to_csv(
            demo / f"list_sizes_live_{c}.csv", index=False)


# ------------------------------------------------------------------ results loader
def test_headlines_from_saved_results():
    from app.results import Saved
    with results_root(False):
        h = Saved("sift1m").headlines()
    for key in ("fused_speedup_b1", "ivf_graph_p50", "faiss_ivf_p50", "sm_busy_naive", "sm_busy_chunked",
                "gpu_vs_cpu", "ours_vs_cpu", "recall_gap", "scale_gap"):
        assert key in h, f"missing headline {key}"
    assert h["fused_speedup_b1"] > 1, "fused should beat two-step at batch 1"
    assert 0 <= h["sm_busy_naive"] < h["sm_busy_chunked"] <= 1
    assert h["ours_vs_cpu"] <= h["gpu_vs_cpu"], "our kernel alone cannot beat the best GPU engine overall"
    assert "pipeline" not in h, "no snapshot in this root"


def test_expected_index_size():
    from app.results import expected_index_gb
    assert abs(expected_index_gb(10_000_000, 128, "warprag-fused") - 5.16) < 1e-9
    assert expected_index_gb(10_000_000, 128, "warprag-ivf") > expected_index_gb(10_000_000, 128, "warprag-fused")



def test_adaptive_headline_matches_the_sweep():
    from app.results import adaptive_headline, best_reaching, load_adaptive, matched_recall, winning_band
    with results_root(False):
        a = load_adaptive("sift1m")
        assert load_adaptive("no-such-dataset") is None
    if a is None:
        return  # no adaptive run saved yet
    h = adaptive_headline(a)
    g = best_reaching(a.at(a.big, "gain"), 0.95)
    p = best_reaching(a.at(a.big, "plain"), 0.95)
    assert g["recall10"] >= 0.95 and p["recall10"] >= 0.95
    plain = a.at(a.big, "plain")  # interpolated rival lies between its measured neighbours
    below, above = plain[plain["recall10"] <= g["recall10"]], plain[plain["recall10"] >= g["recall10"]]
    assert above["qps"].max() <= h["plain_qps"] <= below["qps"].min()
    assert abs(h["speedup"] - g["qps"] / h["plain_qps"]) < 1e-9 and h["gain_recall"] == g["recall10"]
    assert 0 < h["vec_saving"] < 1, "learned policy should scan fewer vectors at the same recall"
    m = matched_recall(a)
    assert set(m["engine"]) >= {"plain", "fixed", "ratio", "gain"}
    assert (m["recall10"] >= m["target"]).all()
    lo, hi = winning_band(a)
    assert 0 < lo <= hi <= 1
    assert "trees" not in a.model, "the dashboard only needs the model metadata"


def test_adaptive_knob_covers_every_lambda():
    from app.dashboard import adaptive_cards, adaptive_knob, adaptive_lams, adaptive_table
    from app.results import adaptive_headline, load_adaptive
    with results_root(False):
        a = load_adaptive("sift1m")
    if a is None:
        return
    lams = adaptive_lams(a)
    assert lams == sorted(lams, reverse=True)
    for e in (1, len(lams) // 2, len(lams)):
        lam, html = adaptive_knob(a, a.big, e)
        assert lam == lams[e - 1] and "recall" in html
    assert "q/s" in adaptive_table(a) and "+" in adaptive_cards(adaptive_headline(a))


# ------------------------------------------------------------------ charts
def test_every_chart_builder_returns_a_figure():
    import plotly.graph_objects as go
    from app import charts as C
    from app.results import Saved

    with results_root(False):
        s = Saved("sift1m")
        figs = [C.qps_vs_batch(s.flat()), C.latency_dumbbell(s.table("latency.csv")), C.recall_qps(s.ivf()),
                C.roofline(s.table("roofline.csv")), C.cluster_sizes(s.table("cluster_sizes_balance.csv")),
                C.timeline_pair(s.timeline("skewed", "naive"), s.timeline("skewed", "chunked"), "t", n_frames=5),
                C.amdahl_bar(8.0, 1.4, 950.0), C.engine_compare([{"method": "warprag-fused", "search_ms": 1.4}]),
                C.recall_gauge(0.8, 16), C.race_bars([], "qps"),
                C.race_bars([{"method": "numpy-flat-cpu", "qps": 100.0, "recall10": 1.0},
                             {"method": "warprag-fused", "qps": 8000.0, "recall10": 1.0}], "qps", 7),
                C.race_bars([{"method": "numpy-flat-cpu", "lat_p50_ms": 40.0},
                             {"method": "warprag-ivf", "lat_p50_ms": 0.3}], "lat_p50_ms")]
        sc = s.table("scale.csv")
        figs += [C.scale_chart(sc, label) for label in C.SCALE_METRICS]
        from app.results import adaptive_headline, load_adaptive
        a = load_adaptive("sift1m")
        if a is not None:
            h = adaptive_headline(a)
            figs += [C.adaptive_recall_qps(a, a.big, highlight=a.model.get("lam_recall95"), band=h.get("band")),
                     C.adaptive_recall_qps(a, int(a.sweep["batch"].min())), C.adaptive_recall_cost(a),
                     C.adaptive_lists_hist(a, h.get("plain_nprobe"), h.get("gain_recall")),
                     C.adaptive_stages(a.profile)]
    for f in figs:
        assert isinstance(f, go.Figure)
        f.to_json()  # must serialise, which is what gradio does with it


def test_timeline_slider_steps_move_the_cursor():
    from app import charts as C
    from app.results import Saved
    with results_root(False):
        s = Saved("sift1m")
        fig = C.timeline_pair(s.timeline("skewed", "naive"), s.timeline("skewed", "chunked"), "t", n_frames=6)
    steps = fig.layout.sliders[0].steps
    assert len(steps) == 6
    xs = [st.args[0]["shapes"][-1]["x0"] for st in steps]  # the cursor line is the last shape
    assert xs == sorted(xs) and xs[0] < xs[-1]


def test_toy_scheduler_balances_with_chunks():
    from app import charts as C
    sizes = np.array([5000] + [100] * 30)
    naive, chunked = C.simulate_schedule(sizes, None), C.simulate_schedule(sizes, 256)
    assert chunked["end_us"].max() < naive["end_us"].max()
    assert naive["nvec"].sum() == chunked["nvec"].sum() == sizes.sum()  # chunking never loses work
    fig, stats = C.schedule_pair(sizes, 256)
    assert fig is not None and stats


def test_diagrams_render_svg():
    from app import diagrams as G
    G.set_measured(2.85)
    pages = [G.fused_step(i) for i in range(len(G.STEPS))] + [G.chunking_idea()]
    for html in pages:
        assert "<svg" in html and "<marker" not in html  # gradio strips <marker>, arrows are polygons
    assert "2.85" in G.fused_step(0)


# ------------------------------------------------------------------ offline replay + app
def test_replay_answers_from_the_snapshot():
    from app.live import Replay
    from app.results import Saved
    with results_root(True):
        s = Saved("sift1m")
        r = Replay(s)
        assert r.available() and r.engines() == ["warprag-fused", "warprag-ivf"]
        a = r.ask(QUESTION, "warprag-fused", k=3)
        assert len(a["passages"]) == 3 and a["total_ms"] > a["search_ms"]
        assert r.ask(QUESTION, "warprag-fused", generate=False)["generate_ms"] == 0
        q = r.quality(QUESTION, 1)
        assert q["recall"] < r.quality(QUESTION, 64)["recall"] == 1.0
        import app.live as L  # replay without the presentation delay
        sleep, L.time.sleep = L.time.sleep, lambda _s: None
        try:
            frames = list(r.race("throughput"))
        finally:
            L.time.sleep = sleep
        assert len(frames[-1][0]) == 2 and len(frames[0][0]) == 0
        t = r.timeline("skewed")
        assert t is not None and len(t["sizes"]) == 8
        assert len(r.recall_curve()) == 7
        assert "pipeline" in s.headlines()


def test_offline_app_builds_with_and_without_snapshot():
    import gradio as gr
    from app.dashboard import build_app, make_lab
    from app.results import Saved
    for snap in (True, False):
        with results_root(snap):
            s = Saved("sift1m")
            demo = build_app(make_lab(offline=True, use_llm=False, saved=s), s)
            assert isinstance(demo, gr.Blocks)


# ------------------------------------------------------------------ plain-script runner
if __name__ == "__main__":
    if not (HAVE_UI and HAVE_SIFT):
        print("skipped: needs gradio + plotly and results/sift1m")
        sys.exit(0)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001 - report every failure, then exit non-zero
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
