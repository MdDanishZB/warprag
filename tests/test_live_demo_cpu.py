"""Live demo: the parts that need no GPU (GPU lock, adaptive search explorer, Ask-tab inspection).

Runs with pytest on Kaggle, or as a plain script anywhere:  python3 tests/test_live_demo_cpu.py
LiveLab is built without its constructor (no corpus, no GPU) and given fake engines.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import explain as X  # noqa: E402
from app.live import LiveLab  # noqa: E402
from bench.adaptive_common import gain_m  # noqa: E402


class _Overlap:
    """Counts how many calls run at once."""

    def __init__(self):
        self.now, self.most, self._m = 0, 0, threading.Lock()

    def __enter__(self):
        with self._m:
            self.now += 1
            self.most = max(self.most, self.now)

    def __exit__(self, *exc):
        with self._m:
            self.now -= 1


class _FakeRag:
    generator = None

    def __init__(self, overlap: _Overlap):
        self.overlap = overlap

    def engine(self, name):
        raise RuntimeError("no GPU engines in this test")

    def retrieve(self, question, engine, k):
        with self.overlap:
            time.sleep(0.03)
        return {"passages": [], "embed_ms": 1.0, "search_ms": 1.0}


class _FakeSearcher:
    device = "cpu"

    def __init__(self, overlap: _Overlap):
        self.overlap = overlap

    def search(self, q, k):
        with self.overlap:
            time.sleep(0.001)
        n = q.shape[0]
        return np.zeros((n, k), np.float32), np.tile(np.arange(k), (n, 1))


def _lab(overlap: _Overlap) -> LiveLab:
    lab = object.__new__(LiveLab)
    lab.gpu = threading.RLock()
    lab.rag = _FakeRag(overlap)
    lab.n, lab.dim = 100, 8
    return lab


def _in_threads(fns) -> list:
    out, errs = [None] * len(fns), []

    def run(i, f):
        try:
            out[i] = f()
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=run, args=(i, f)) for i, f in enumerate(fns)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert not any(t.is_alive() for t in ts), "a call never finished (deadlock?)"
    if errs:
        raise errs[0]
    return out


def test_gpu_calls_never_overlap():
    ov = _Overlap()
    lab = _lab(ov)
    _in_threads([lambda: lab.ask("q", "warprag-fused", 5, generate=False) for _ in range(6)])
    assert ov.most == 1, f"{ov.most} GPU calls ran at the same time"


def test_lock_is_reentrant():
    lab = _lab(_Overlap())

    def nested():
        with lab.gpu:  # a locked method called while the lock is held must not deadlock
            return lab.ask("q", "warprag-fused", 5, generate=False)

    r = _in_threads([nested])[0]
    assert r["engine"] == "warprag-fused"


def test_race_releases_the_lock_between_engines():
    """A race step can resume on another thread, and other users get the GPU between engines."""
    ov = _Overlap()
    lab = _lab(ov)
    names = ("numpy-flat-cpu", "warprag-fused")
    lab.queries = lambda: np.zeros((300, 8), np.float32)
    lab.ground_truth = lambda: np.tile(np.arange(10), (300, 1))
    lab._race_engine = lambda name: _FakeSearcher(ov)
    import app.live as live
    old = live.RACE_ORDER
    live.RACE_ORDER = names
    try:
        gen = lab.race("throughput")
        steps, free_between = [], []
        while True:
            try:
                steps.append(_in_threads([lambda: next(gen)])[0])  # each step on a fresh thread
            except StopIteration:
                break
            got = lab.gpu.acquire(blocking=False)  # someone else can take the GPU now
            free_between.append(got)
            if got:
                lab.gpu.release()
    finally:
        live.RACE_ORDER = old
    rows, msg, total = steps[-1]
    assert [r["method"] for r in rows] == list(names), msg
    assert all(r["recall10"] == 1.0 for r in rows)
    assert all(free_between), "the race held the GPU lock across a yield"
    assert ov.most == 1


def test_race_skips_a_failing_engine():
    ov = _Overlap()
    lab = _lab(ov)
    lab.queries = lambda: np.zeros((300, 8), np.float32)
    lab.ground_truth = lambda: np.tile(np.arange(10), (300, 1))

    def engine(name):
        if name == "faiss-ivf-gpu":
            raise RuntimeError("faiss missing")
        return _FakeSearcher(ov)

    lab._race_engine = engine
    import app.live as live
    old = live.RACE_ORDER
    live.RACE_ORDER = ("numpy-flat-cpu", "faiss-ivf-gpu")
    try:
        msgs = [m for _, m, _ in lab.race("latency")]
    finally:
        live.RACE_ORDER = old
    assert any("Skipped faiss-ivf-gpu" in m for m in msgs)
    assert not lab.gpu._is_owned()  # released after the failure


# ------------------------------------------------------------------ phase 1a: adaptive search explorer
P8, P1 = 8, 2
SIZES = np.array([50, 40, 300, 20, 25, 400, 30, 35])
PRED = np.array([2.0, 0.1, 1.5, 0.0, 0.05, 0.9], np.float32)       # ranks 2..7
PROBES = np.array([11, 3, 7, 0, 5, 9, 2, 14])                        # groups in centroid order


def _list_of():
    """Passage p lives in group p // 10 (20 groups, 200 passages)."""
    return np.arange(200) // 10


def _x(m_kernel=None, exact=(110, 111, 30, 31, 32, 70, 71, 72, 1, 2), lam=1e-3):
    m = X.model_budget(PRED, SIZES, lam, P1, P8) if m_kernel is None else m_kernel
    return X.build(probes=PROBES, sizes=SIZES, pred=PRED, lam=lam, p1=P1, m_kernel=m, exact_ids=np.array(exact),
                   list_of=_list_of(), adaptive_ids=np.array(exact[:8] + (150, 151)),
                   plain_ids=np.array(exact[:9] + (160,)), plain_nprobe=6)


def test_oracle_is_the_furthest_group_rank_plus_one():
    # exact neighbours in groups 11 (rank 0), 3 (rank 1), 7 (rank 2), 0 (rank 3): m* = 4, not 4 distinct groups
    r = X.ranks(np.array([110, 111, 30, 31, 70, 1]), _list_of(), PROBES)
    assert sorted(r.tolist()) == [0, 0, 1, 1, 2, 3]
    assert X.oracle(r, P8) == (4, False)
    r2 = X.ranks(np.array([110, 30, 70]), _list_of(), PROBES)         # 3 groups but furthest is rank 2
    assert X.oracle(r2, P8) == (3, False)
    r3 = X.ranks(np.array([110, 190]), _list_of(), PROBES)            # group 19 is not among the 8 candidates
    assert X.oracle(r3, P8) == (P8, True)


def test_budget_is_the_production_cost_rule():
    for lam in (1e-4, 1e-3, 5e-3, 2e-2, 1.0):
        m = X.model_budget(PRED, SIZES, lam, P1, P8)
        ref = int(gain_m(PRED[None, :], SIZES[None, :], lam, P1, P8)[0])
        assert m == ref
        sc = X.cost_curve(PRED, SIZES, lam, P1)
        assert P1 + int(np.argmax(sc)) == m, (lam, sc)
    assert X.model_budget(PRED, SIZES, 1.0, P1, P8) == P1               # expensive vectors: round 1 only
    assert X.model_budget(PRED, SIZES, 0.0, P1, P8) >= 5                 # free vectors: every useful group


def test_explanation_numbers():
    x = _x()
    m = x["m_kernel"]
    assert x["decision_matches"]
    assert x["vectors_adaptive"] == SIZES[:m].sum() and x["vectors_plain"] == SIZES[:6].sum()
    assert abs(x["vectors_saved"] - (1 - SIZES[:m].sum() / SIZES[:6].sum())) < 1e-12
    assert x["m_oracle"] == 4 and not x["oracle_beyond"]
    assert x["recall_adaptive"] == 0.8 and x["recall_plain"] == 0.9
    assert x["pred"][:P1] == [None, None] and len(x["pred"]) == len(x["true"]) == P8
    assert sum(x["true"]) == 10 and len(x["score"]) == P8 - P1 + 1
    import json
    json.dumps(x)  # the snapshot stores it


def test_mismatch_is_flagged_not_hidden():
    x = _x(m_kernel=7)
    assert not x["decision_matches"] and x["m_kernel"] == 7
    assert x["vectors_adaptive"] == SIZES[:7].sum()                     # cards follow the kernel's decision
    from app.dashboard import explorer_check
    assert "differs" in explorer_check(x)
    assert "reproduces" in explorer_check(_x())


def test_verdict_wording():
    x = _x()
    x.update(m_kernel=3, m_oracle=4, recall_adaptive=0.8)
    assert X.verdict(x).startswith("The model stopped 1 group before the oracle") and "8 of the 10" in X.verdict(x)
    x.update(m_kernel=6)
    assert "scanned 2 groups more" in X.verdict(x)
    x.update(oracle_beyond=True)
    assert "beyond the 8 candidate groups" in X.verdict(x)


def test_explorer_chart_and_cards():
    from app import charts as C
    from app.dashboard import explorer_cards, explorer_story
    x = _x()
    x.update(lat_adaptive_ms=1.7, lat_plain_ms=0.45, verdict=X.verdict(x))
    fig = C.adaptive_explain(x)
    names = {t.name for t in fig.data}
    assert {"predicted neighbours · scanned", "true neighbours (exact search)"} <= names
    html = explorer_cards(x)
    assert "vectors scanned" in html and "batch-1 latency" in html and f"{x['vectors_adaptive']:,}" in html
    assert "oracle" in explorer_story(x)


def test_offline_explorer_replays_the_nearest_lambda():
    import json
    import tempfile
    from app.live import Replay
    from app.results import Saved

    runs = []
    for lam in (1e-2, 1e-3, 1e-4):
        x = _x(lam=lam)
        x.update(lat_adaptive_ms=1.7, lat_plain_ms=0.45, question="q", verdict=X.verdict(x),
                 passages={"adaptive": [], "plain": [], "exact": []}, exact_ids=[])
        runs.append(x)
    cache = {"q": {"lam95": 1e-3, "plain_nprobe": 6, "runs": runs}}
    import os
    old = os.environ.get("WARPRAG_RESULTS")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "demo").mkdir()
        (Path(tmp) / "demo" / "explain_cache.json").write_text(json.dumps(cache))
        os.environ["WARPRAG_RESULTS"] = tmp
        try:
            r = Replay(Saved("sift1m"))
            assert r.explorer_questions() == ["q"]
            d = r.adaptive_defaults()
            assert d["lams"] == [1e-2, 1e-3, 1e-4] and d["plain_nprobe"] == 6
            assert r.explain("q", 2e-4)["lam"] == 1e-4 and r.explain("q")["lam"] == 1e-3
            try:
                r.explain("not recorded")
                raise AssertionError("expected KeyError")
            except KeyError:
                pass
        finally:
            if old is None:
                os.environ.pop("WARPRAG_RESULTS", None)
            else:
                os.environ["WARPRAG_RESULTS"] = old


def test_app_builds_with_the_explorer_tab():
    import os
    import gradio as gr
    sys.path.insert(0, str(ROOT / "tests"))
    from test_dashboard_cpu import HAVE_SIFT, results_root
    if not HAVE_SIFT:
        return
    from app.dashboard import build_app
    from app.live import Replay
    from app.results import Saved
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    for with_cache in (True, False):
        with results_root(True) as root:
            if with_cache:
                import json
                x = _x()
                x.update(lat_adaptive_ms=1.7, lat_plain_ms=0.45, question="q", verdict=X.verdict(x),
                         passages={"adaptive": [], "plain": [], "exact": []}, exact_ids=[])
                (root / "demo" / "explain_cache.json").write_text(json.dumps({"q": {"lam95": 1e-3, "runs": [x]}}))
            s = Saved("sift1m")
            demo = build_app(Replay(s), s)
            assert isinstance(demo, gr.Blocks)


# ------------------------------------------------------------------ phase 2a: Ask-tab retrieval inspection
def _pass(i):
    return {"id": i, "title": f"Article {i}", "text": "t", "distance": 0.1 * i}


def test_inspection_marks_exact_and_groups():
    found = [_pass(i) for i in (110, 30, 150)]
    ins = X.inspect(found, np.array([110, 30, 31, 70, 1]), _list_of(), PROBES, scanned=4, total=20)
    assert [p["exact"] for p in ins["passages"]] == [True, True, False]
    assert ins["found"] == 2 and ins["k"] == 5 and ins["groups_scanned"] == 4
    # 110 -> group 11 (rank 0), 30 -> group 3 (rank 1), 150 -> group 15 (not among the candidates)
    assert [p["where"] for p in ins["passages"]] == ["group #1 of the 4 searched", "group #2 of the 4 searched",
                                                     "group outside the searched ones"]
    assert "where" not in found[0]  # copies, the originals (prompt order for the LLM) are untouched
    flat = X.inspect(found, [110, 30])
    assert "where" not in flat["passages"][0] and flat["groups_scanned"] is None


def test_answer_card_cites_numbered_sources():
    from app import theme as T
    srcs = [{"title": "Season"}, {"title": "Axial tilt"}, {"title": "Orbit"}]
    html = T.answer_html("q", "Because of the tilt [2] and <b> [7].", srcs)
    assert T.cited("Because of the tilt [2] and [7].", 3) == {2}
    assert '<span class="wr-cite">[2]</span>' in html and "[7]" in html and "wr-cite\">[7]" not in html
    assert '<li class="used">[2] Axial tilt</li>' in html and '<li class="">[1] Season</li>' in html
    assert "&lt;b&gt;" in html  # the answer is escaped
    assert "wr-sources" not in T.answer_html("q", "plain")


def test_passage_cards_show_the_group():
    from app import theme as T
    html = T.passages_html([{**_pass(3), "where": "group #2 of the 16 searched"}], exact_ids={3})
    assert "group #2 of the 16 searched · distance" in html and "✓" in html


def test_ask_header_line():
    from app.dashboard import ask_inspection_line
    line = ask_inspection_line({"found": 4, "k": 5, "groups_scanned": 11, "groups_total": 256})
    assert "<b>4</b> of the 5" in line and "<b>11</b> of 256 groups" in line
    assert "groups" not in ask_inspection_line({"found": 5, "k": 5, "groups_scanned": None})


def test_ask_survives_a_failed_inspection():
    lab = _lab(_Overlap())  # no GPU here: the inspection fails, the answer must not
    r = lab.ask("q", "warprag-ivf-adaptive", 5, generate=False)
    assert "error" in r["inspect"] and r["engine"] == "warprag-ivf-adaptive"
    from app.live import CHAT_ENGINES, IVF_ENGINES
    assert "warprag-ivf-adaptive" in CHAT_ENGINES and set(IVF_ENGINES) <= set(CHAT_ENGINES)


# ------------------------------------------------------------------ plain-script runner
if __name__ == "__main__":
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
