"""Live demo: the parts that need no GPU (GPU lock, adaptive search explorer, Ask-tab inspection,
your-documents knowledge base, measured router with a simulated crowd,
warm-up / system check, snapshot replay, animated widgets).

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


# ------------------------------------------------------------------ phase 2b: your documents (knowledge base 2)
import contextlib  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402

from rag import library as L  # noqa: E402


def _embed(texts):
    """Deterministic stand-in for MiniLM: a normalised bag of hashed words (16-d)."""
    out = np.zeros((len(texts), 16), np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, sum(map(ord, w)) % 16] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


@contextlib.contextmanager
def _data_dir():
    old = os.environ.get("WARPRAG_DATA")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["WARPRAG_DATA"] = tmp
        try:
            yield Path(tmp)
        finally:
            if old is None:
                os.environ.pop("WARPRAG_DATA", None)
            else:
                os.environ["WARPRAG_DATA"] = old


def test_passages_remember_their_pages():
    pages = [(1, "a " * 100), (2, "b " * 100), (3, "c " * 20)]
    ch = L.chunk_pages(pages, "Physics", words=150, min_words=30)
    assert [c["title"] for c in ch] == ["Physics, pp. 1–2", "Physics, pp. 2–3"]
    assert [len(c["text"].split()) for c in ch] == [150, 70] and [c["id"] for c in ch] == [0, 1]
    tail = L.chunk_pages([(1, "x " * 160), (2, "y " * 10)], "Book")      # 10-word tail merged into p. 1–2
    assert len(tail) == 1 and tail[0]["title"] == "Book, pp. 1–2" and len(tail[0]["text"].split()) == 170
    assert L.chunk_pages([(1, "one page only " * 5)], "Notes")[0]["title"] == "Notes"   # unpaged text file
    assert L.chunk_pages([(4, "w " * 40)], "B", start_id=7)[0]["id"] == 7


def test_text_extraction_and_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "my_notes.txt").write_text("Page one text-\nwrapped here.\fPage two.")
        title, pages = L.extract_pages(t / "my_notes.txt")
        assert title == "my notes" and pages == [(1, "Page one textwrapped here."), (2, "Page two.")]
        (t / "empty.md").write_text("   \n ")
        (t / "slides.pptx").write_text("x")
        for bad in ("empty.md", "slides.pptx"):
            try:
                L.extract_pages(t / bad)
                raise AssertionError(f"{bad} should be refused")
            except L.ExtractionError:
                pass


def test_scanned_pdf_is_refused():
    old = L._pdf_pages
    L._pdf_pages = lambda path, max_pages: ("Scan", ["", "12", "", ""])   # 1 word in 4 pages: no text layer
    try:
        L.extract_pages("book.pdf")
        raise AssertionError("expected ExtractionError")
    except L.ExtractionError as e:
        assert "scanned" in str(e)
    finally:
        L._pdf_pages = old


def test_build_save_load_and_upload_limits():
    with _data_dir() as d:
        f = d / "book.txt"
        f.write_text(("Seasons are caused by axial tilt. " * 40 + "\f") * 3)
        kb = L.build_kb("library", [f], embed=_embed)
        assert kb.n == kb.emb.shape[0] and kb.docs[0]["pages"] == 3 and kb.summary()["passages"] == kb.n
        L.save_kb(kb)
        back = L.load_kb("library")
        assert back.n == kb.n and np.allclose(back.emb, kb.emb) and back.passages[0]["title"].startswith("book, p")
        assert L.load_kb("missing") is None
        for limits, word in (({**L.UPLOAD_LIMITS, "chunks": 1}, "passages"), ({**L.UPLOAD_LIMITS, "bytes": 10}, "MB")):
            try:
                L.build_kb("upload", [f], embed=_embed, limits=limits)
                raise AssertionError("limit not enforced")
            except L.ExtractionError as e:
                assert word in str(e)
        try:
            L.kb_dir("../escape")
            raise AssertionError("unsafe name accepted")
        except ValueError:
            pass


class _NumpyExact:
    """CPU stand-in for the fused kernel: exact squared-L2 search."""

    def build(self, xb):
        self.xb = np.asarray(xb)

    def search(self, q, k):
        d = ((self.xb[None, :, :] - np.asarray(q)[:, None, :]) ** 2).sum(-1)
        i = np.argsort(d, axis=1)[:, :k]
        return np.take_along_axis(d, i, axis=1), i


@contextlib.contextmanager
def _cpu_kb_lab():
    import baselines.common as bc
    import rag.embed as re_
    lab = _lab(_Overlap())
    lab._uploads = __import__("collections").OrderedDict()
    lab.library = None

    def attach(kb):
        kb.engine = _NumpyExact()
        kb.engine.build(kb.emb)
        return kb
    lab._attach = attach
    old = (bc.to_device, re_.embed_query, L.build_kb)
    bc.to_device, re_.embed_query = (lambda x: x), (lambda q: _embed([q]))
    real_build = L.build_kb
    L.build_kb = lambda name, files, embed=None, limits=None: real_build(name, files, embed=_embed, limits=limits)
    try:
        yield lab
    finally:
        bc.to_device, re_.embed_query, L.build_kb = old


def test_upload_ask_and_eviction():
    from app.live import MAX_UPLOADS
    with _data_dir() as d, _cpu_kb_lab() as lab:
        f = d / "solar.txt"
        f.write_text("The Sun is a star at the centre of the solar system. " * 30 + "\f" +
                     "Jupiter is the largest planet and has many moons. " * 30)
        uid, info = lab.kb_upload(str(f))
        assert info["docs"] == 1 and info["doc_list"][0]["title"] == "solar"
        r = lab.kb_ask(uid, "largest planet moons", k=3, generate=False)
        assert r["passages"][0]["title"] == "solar, p. 2" and r["engine"] == "warprag-fused"
        assert r["n_passages"] == info["passages"] and r["search_ms"] >= 0
        assert len(lab.kb_ask(uid, "sun", k=50, generate=False)["passages"]) == info["passages"]  # k capped at n
        ids = [lab.kb_upload(str(f))[0] for _ in range(MAX_UPLOADS)]   # the first upload falls out
        try:
            lab.kb_ask(uid, "sun", generate=False)
            raise AssertionError("evicted upload still answered")
        except KeyError as e:
            assert "upload it again" in str(e)
        assert lab.kb_ask(ids[-1], "sun", generate=False)["passages"]
        try:
            lab.kb_ask("library", "sun", generate=False)
            raise AssertionError("no library loaded")
        except KeyError as e:
            assert "rag.library build" in str(e)


def test_kb_answer_cites_book_and_page():
    from app.dashboard import kb_answer, kb_cards
    r = {"n_passages": 4210, "search_ms": 0.05, "answer": "Tilt [1].", "generate_ms": 800.0,
         "passages": [{"id": 3, "title": "Astronomy, p. 734", "text": "Axial tilt...", "distance": 0.4}]}
    head, ans, pas = kb_answer("Why seasons?", r)
    assert "<b>4,210</b> passages" in head and "exact" in head
    assert '<li class="used">[1] Astronomy, p. 734</li>' in ans and "Astronomy, p. 734" in pas
    cards = kb_cards({"docs": 2, "pages": 2010, "words": 750000, "passages": 5000, "extract_s": 40.0,
                      "embed_s": 4.0, "doc_list": [{"title": "Astronomy"}, {"title": "Physics"}]}, "books")
    assert "2,010" in cards and "5,000" in cards and "Astronomy, Physics" in cards


def test_app_builds_the_live_documents_tab():
    """The live branch of the tab (library loaded + upload widgets) builds."""
    import gradio as gr
    sys.path.insert(0, str(ROOT / "tests"))
    from test_dashboard_cpu import HAVE_SIFT, results_root
    if not HAVE_SIFT:
        return
    from app.dashboard import build_app
    from app.live import Replay
    from app.results import Saved
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    for lib in (None, {"name": "library", "docs": 1, "pages": 10, "words": 3000, "passages": 20, "extract_s": 1.0,
                       "embed_s": 0.2, "doc_list": [{"title": "Astronomy"}]}):
        with results_root(True):
            s = Saved("sift1m")
            lab = Replay(s)
            lab.live = True                      # take the live code paths without a GPU
            lab.library_info = lambda lib=lib: lib
            assert isinstance(build_app(lab, s), gr.Blocks)


# ------------------------------------------------------------------ phase 3: many users, measured router
import pandas as pd  # noqa: E402

from app.router import Router  # noqa: E402


def _sweep(ad_recall=0.956, pl_recall=0.963):
    """Shaped like the T4 numbers: adaptive pays ~1.2 ms per call, scans ~30% fewer vectors."""
    rows = []
    for b in (1, 4, 16, 64, 256, 1024, 4096):
        for e, fixed, per_q, rec, par in (("plain", 0.35, 0.155, pl_recall, 40), ("adaptive", 1.4, 0.09, ad_recall, 5e-5)):
            ms = fixed + per_q * b
            rows.append({"engine": e, "param": par, "batch": b, "n_queries": max(512, 16 * b), "qps": b / ms * 1e3,
                         "total_ms": ms, "lat_p50_ms": ms, "lat_p99_ms": ms * 1.3, "recall10": rec})
    return pd.DataFrame(rows)


def test_router_follows_the_measured_crossover():
    r = Router(_sweep())
    # adaptive wins once 1.4 + 0.09 b < 0.35 + 0.155 b, i.e. b > ~16: first measured size is 64
    assert r.crossover() == 64
    assert r.choose(1)["engine"] == "plain" and r.choose(4096)["engine"] == "adaptive"
    assert "× the q/s of normal IVF" in r.choose(4096)["reason"]
    assert r.param["plain"] == 40 and abs(r.recall["adaptive"] - 0.956) < 1e-9
    e = r.estimate("adaptive", 100)            # between measured sizes: log-log interpolation
    lo, hi = r.estimate("adaptive", 64)["qps"], r.estimate("adaptive", 256)["qps"]
    assert lo < e["qps"] < hi and abs(e["batch_ms"] - 100 / e["qps"] * 1e3) < 1e-9


def test_router_never_picks_an_engine_below_the_recall_target():
    r = Router(_sweep(ad_recall=0.93))
    assert r.choose(4096)["engine"] == "plain" and "not eligible" in r.choose(4096)["reason"]
    assert r.crossover() is None
    tight = Router(_sweep(), max_p99_ms=5.0)   # a latency limit removes adaptive IVF at big batches
    assert tight.choose(4096)["engine"] == "plain"
    none_ok = Router(_sweep(ad_recall=0.9, pl_recall=0.91))
    assert "no engine meets" in none_ok.choose(64)["reason"]


def _crowd_lab(n=64, dim=16):
    rng = np.random.default_rng(0)
    corpus = rng.normal(size=(300, dim)).astype(np.float32)
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    q = corpus[rng.choice(300, n, replace=False)] + rng.normal(0, 0.01, (n, dim)).astype(np.float32)
    exact = _NumpyExact()
    exact.build(corpus)
    gt = exact.search(q, 10)[1]

    class Rag:
        generator = None
        passages = [{"id": i, "title": f"P{i}", "text": "t"} for i in range(300)]

        def engine(self, name):
            return exact

    lab = _lab(_Overlap())
    lab.rag = Rag()
    lab.router = lambda r=Router(_sweep()): r
    lab._crowd_questions = lambda: (q, gt)
    lab._router_engine = lambda name: exact    # both "engines" exact on the CPU: recall 1, same results
    return lab, corpus


def test_crowd_serves_the_batch_and_reports_both_engines():
    import baselines.common as bc
    import rag.embed as re_
    lab, corpus = _crowd_lab()
    old = (bc.to_device, re_.embed_query)
    bc.to_device, re_.embed_query = (lambda x: x), (lambda q: corpus[7:8].copy())
    try:
        x = lab.crowd(64, "auto")
        assert x["n"] == 64 and x["router"] == "adaptive" and x["used"] == "adaptive" and x["crossover"] == 64
        assert set(x["results"]) == {"plain", "adaptive"} and x["results"]["plain"]["recall10"] == 1.0
        assert "passages" not in x and not x["own_question"]
        one = lab.crowd(1, "auto")
        assert one["used"] == "plain"
        forced = lab.crowd(1, "adaptive", question="my question")
        assert forced["used"] == "adaptive" and forced["router"] == "plain" and forced["own_question"]
        assert forced["passages"][0]["id"] == 7 and forced["passages"][0]["exact"]
        assert forced["results"]["plain"]["recall10"] is None        # only the presenter's question: no ground truth
        assert lab.crowd(10_000, "auto")["n"] == 64                   # capped at the test set
    finally:
        bc.to_device, re_.embed_query = old


def test_crowd_cards_line_and_chart():
    from app import charts as C
    from app.dashboard import crowd_cards, crowd_line
    r = Router(_sweep())
    res = {e: {"batch_ms": v["batch_ms"], "qps": v["qps"], "recall10": v["recall10"]}
           for e, v in r.choose(1024)["estimates"].items()}
    x = {"n": 1024, "mode": "plain", "used": "plain", "router": "adaptive", "reason": "r", "results": res,
         "crossover": 64, "own_question": True}
    cards = crowd_cards(x)
    assert "1,024" in cards and "the router would pick adaptive IVF" in cards and "your question" in cards
    assert "✓ the router's pick was the faster engine" in crowd_line(x) and "from 64 questions" in crowd_line(x)
    fig = C.router_chart(r, 1024, "plain", res)
    assert any("this run" in (t.name or "") for t in fig.data) and len(fig.data) >= 3


def test_offline_router_tab_replays_the_saved_sweep():
    import gradio as gr
    import shutil
    sys.path.insert(0, str(ROOT / "tests"))
    from test_dashboard_cpu import HAVE_SIFT, RAG, SIFT
    if not HAVE_SIFT:
        return
    from app.dashboard import build_app
    from app.live import Replay
    from app.results import Saved
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    old = os.environ.get("WARPRAG_RESULTS")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "sift1m").symlink_to(SIFT, target_is_directory=True)
        shutil.copytree(RAG, root / "rag")                      # a copy: the test writes the sweep into it
        _sweep().to_csv(root / "rag" / "router_sweep.csv", index=False)
        os.environ["WARPRAG_RESULTS"] = tmp
        try:
            s = Saved("sift1m")
            lab = Replay(s)
            x = lab.crowd(4096, "auto")
            assert x["replayed"] and x["used"] == "adaptive" and x["crossover"] == 64
            assert isinstance(build_app(lab, s), gr.Blocks)
        finally:
            if old is None:
                os.environ.pop("WARPRAG_RESULTS", None)
            else:
                os.environ["WARPRAG_RESULTS"] = old


# ------------------------------------------------------------------ phase 4: warm-up, system check, snapshot replay
class _WarmLab:
    """Just enough of LiveLab for warm_up(); records what was built."""
    live = True

    def __init__(self, fail_explain=False, router=True, library=False):
        self.built, self.fail_explain = [], fail_explain
        self._router = Router(_sweep()) if router else None
        self._library = library

        class Rag:
            generator = None
            engine_errors = {"faiss-flat-gpu": "faiss missing"}
        self.rag = Rag()

    def engines(self):
        return ["warprag-fused", "warprag-ivf-adaptive"]

    def ask(self, q, e, k, generate=False):
        self.built.append(e)
        return {"generate_ms": 0.0}

    def map_layout(self):
        return {"cxy": np.zeros((256, 2)), "sample": np.arange(4000)}

    def explain(self, q, lam=None):
        if self.fail_explain:
            raise RuntimeError("kernel launch failed")
        return {"decision_matches": True, "m_kernel": 11, "m_oracle": 14}

    def router(self):
        return self._router

    def crowd(self, n, mode):
        self.built.append(f"crowd{n}")

    def library_info(self):
        return {"docs": 2, "pages": 2000, "passages": 5000} if self._library else None

    def kb_ask(self, which, q, k, generate=False):
        self.built.append("library")

    def ground_truth(self):
        self.built.append("gt")

    def _race_engine(self, name):
        self.built.append(name)

    def _ivf(self, c):
        self.built.append(c)


def test_warmup_builds_everything_and_never_stops_on_a_failure():
    from app.warmup import FAIL, OK, WARN, summary, warm_up
    lab = _WarmLab(fail_explain=True)
    checks = {c.name: c for c in warm_up(lab)}
    assert checks["GPU"].status == FAIL                      # no CuPy on this machine: reported, not raised
    assert checks["Adaptive search explorer"].status == FAIL and "kernel launch failed" in checks["Adaptive search explorer"].detail
    assert checks["Search engines (kernels compiled)"].status == WARN and "faiss-flat-gpu" in checks["Search engines (kernels compiled)"].detail
    assert checks["Language model"].status == WARN and checks["Router (Many users)"].status == OK
    assert checks["Your documents library"].status == WARN
    assert {"warprag-fused", "warprag-ivf-adaptive", "crowd64", "gt", "kmeans", "skewed"} <= set(lab.built)
    assert lab.health and summary(lab.health) == "something failed: see below"
    quick = _WarmLab(router=False, library=True)
    names = [c.name for c in warm_up(quick, quick=True)]
    assert "Benchmark race engines" not in names and "library" in quick.built
    assert {c.name: c for c in quick.health}["Router (Many users)"].status == WARN


def test_system_check_panel():
    from app.dashboard import health_html
    from app.results import Saved
    from app.warmup import warm_up
    lab = _WarmLab()
    label, table = health_html(lab, Saved("sift1m"))
    assert "skipped" in label and "Re-check" in table
    warm_up(lab, quick=True)
    label, table = health_html(lab, Saved("sift1m"))
    assert label.startswith("System check:") and "Router (Many users)" in table and "✓" in table


def test_snapshot_lambda_positions_include_the_models_own():
    from app.snapshot import explain_lams
    lams = [float(x) for x in np.geomspace(1e-2, 1e-6, 15)]
    got = explain_lams(lams, 5.18e-5)
    assert lams[0] in got and lams[-1] in got and len(got) in (5, 6)
    assert min(abs(np.log(l / 5.18e-5)) for l in got) < 0.4
    assert got == sorted(got, reverse=True)                # cheapest first, like the slider
    assert explain_lams([], 3e-5) == [3e-5]


def test_offline_ask_replays_the_recorded_inspection():
    import json
    from app.live import Replay
    from app.results import Saved
    ins = X.inspect([{"id": 3, "title": "A", "text": "t", "distance": 0.1}], [3, 4], _list_of(), PROBES, 6, 20)
    chat = {"q": {"answer": "a [1]", "generate_ms": 900.0, "embed_ms": 8.0, "compare": [],
                  "engines": {"warprag-ivf-adaptive": {"passages": ins["passages"], "search_ms": 1.7, "inspect": ins},
                              "warprag-fused": {"passages": ins["passages"], "search_ms": 0.9}}}}
    old = os.environ.get("WARPRAG_RESULTS")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "demo").mkdir()
        (Path(tmp) / "demo" / "chat_cache.json").write_text(json.dumps(chat))
        os.environ["WARPRAG_RESULTS"] = tmp
        try:
            r = Replay(Saved("sift1m"))
            assert r.ask("q", "warprag-ivf-adaptive")["inspect"]["groups_scanned"] == 6
            assert "inspect" not in r.ask("q", "warprag-fused")
            assert "warprag-ivf-adaptive" in r.engines()
        finally:
            if old is None:
                os.environ.pop("WARPRAG_RESULTS", None)
            else:
                os.environ["WARPRAG_RESULTS"] = old


# ------------------------------------------------------------------ UI-1: animated widgets, staging, chips
def test_widget_payloads_are_clean_json():
    import json
    from app import widgets as W
    d = W.payload({"a": np.float32(1.5), "b": np.arange(3), "c": float("nan"), "d": (1, float("inf")), 7: "k"})
    assert json.loads(d) == {"a": 1.5, "b": [0, 1, 2], "c": None, "d": [1, None], "7": "k"}
    assert W.payload(None) == ""
    p = W.pulse_payload("q/s", 11157.5, "q/s", [6437, 10945])
    assert p["bars"] == [6437 / 10945, 1.0] and p["value"] == 11157.5
    assert W.pulse_payload("x", 0, bars=[0, 0])["bars"] == [0.0, 0.0]


def test_widget_script_and_wiring():
    from app import widgets as W
    head = W.head()
    assert head.startswith("<script>") and "WarpRAG" in head and "renderers.pulse" in head
    for kind in W.KINDS:                                   # every Python kind has a JS renderer
        assert f"renderers.{kind} =" in head, kind
    js = W.js_on_load("pulse")
    assert "watch('value', go)" in js and "WarpRAG.render('pulse'" in js
    import gradio as gr
    with gr.Blocks():
        w = W.widget("pulse", 120, W.pulse_payload("x", 1))
    assert "wr-w-pulse" in w.html_template and "wr-stagepanel" in w.html_template
    try:
        W.widget("nope")
        raise AssertionError("unknown kind accepted")
    except ValueError:
        pass


def test_staged_handlers_show_work_first():
    from app.dashboard import staged
    from app import theme as T
    run = staged(lambda a, b: (f"{a}{b}", "x", "y"), 3, 1, lambda a, b: f"working on {a}")
    steps = list(run("q", 2))
    assert len(steps) == 2 and steps[0][1] == T.working("working on q") and steps[1] == ("q2", "x", "y")
    one = list(staged(lambda: "done", 1, 0, "busy")())
    assert one[0] == T.working("busy") and one[1] == "done"


# ------------------------------------------------------------------ UI-2: the live search pipeline (Ask tab)
def _events(gen_ms=900.0):
    ins = X.inspect([{"id": 110, "title": "A", "text": "t", "distance": 0.1}], [110, 30], _list_of(), PROBES, 4, 20)
    return [{"stage": "embed", "embed_ms": 9.5},
            {"stage": "search", "search_ms": 0.9, "passages": [{"id": 110, "title": "A", "text": "t", "distance": 0.1}],
             "inspect": ins, "n_passages": 100000, "engine": "warprag-ivf"},
            {"stage": "token", "text": "Axial", "generate_ms": 100.0},
            {"stage": "token", "text": "Axial tilt [1]", "generate_ms": 300.0},
            {"stage": "done", "answer": "Axial tilt [1].", "generate_ms": gen_ms}]


def test_ask_state_and_pipeline_payload():
    from app import widgets as W
    s = W.ask_state(None, {"stage": "start"})
    assert s["stage"] == 0 and W.pipeline_payload(s)["stage"] == 0
    stages = []
    for ev in _events():
        s = W.ask_state(s, ev)
        stages.append(s["stage"])
    assert stages == [1, 2, 3, 3, 4] and s["answer"] == "Axial tilt [1]." and not s["gen_off"]
    p = W.pipeline_payload(s, "WarpRAG IVF")
    assert p["groups"] == [4, 20] and p["found"] == [1, 2] and p["words"] == 3 and p["n_passages"] == 100000
    assert p["embed_ms"] == 9.5 and p["search_ms"] == 0.9 and p["generate_ms"] == 900.0
    off = W.ask_state(W.ask_state(None, {"stage": "start"}), {"stage": "done", "answer": "(off)", "generate_ms": 0.0})
    assert off["gen_off"]


def test_ask_frames_stream_the_answer():
    from app import widgets as W
    from app.dashboard import ask_frame
    s, frames = W.ask_state(None, {"stage": "start"}), []
    for ev in _events():
        s = W.ask_state(s, ev)
        frames.append(ask_frame("Why seasons?", s, "WarpRAG IVF"))
    pay, head, ans, pas = frames[0]                       # embed done: nothing below the widget yet
    assert head == "" and ans == "" and pas == ""
    _, head, ans, pas = frames[1]                         # search done: passages + header, no answer yet
    assert "<b>100,000</b>" in head and "group #1 of the 4 searched" in pas and ans == ""
    assert frames[2][2].endswith("</div>") and "▍" in frames[2][2] and "wr-sources" not in frames[2][2]
    final = frames[-1][2]
    assert "▍" not in final and '<li class="used">[1] A</li>' in final and "static" in final
    assert frames[3][3] == frames[1][3]                   # passages unchanged while the answer streams


def test_live_ask_stream_writes_outside_the_gpu_lock():
    lab = _lab(_Overlap())
    seen = []

    class Gen:
        def answer_stream(self, q, passages):
            seen.append(lab.gpu._is_owned())              # generation must not hold the GPU lock
            for w in ("Axial ", "tilt ", "[1]."):
                yield w

    lab.rag.generator = Gen()
    lab._retrieve = lambda q, e, k: {"embed_ms": 9.0, "search_ms": 0.8, "passages": [], "inspect": {"error": "x"},
                                     "n_passages": 10, "engine": e}
    import app.live as live
    old = live.STREAM_EVERY
    live.STREAM_EVERY = 0.0
    try:
        evs = list(lab.ask_stream("q", "warprag-fused", 5, True))
    finally:
        live.STREAM_EVERY = old
    assert [e["stage"] for e in evs] == ["embed", "search", "token", "token", "token", "done"]
    assert evs[-1]["answer"] == "Axial tilt [1]." and seen == [False]
    no_gen = list(lab.ask_stream("q", "warprag-fused", 5, False))
    assert [e["stage"] for e in no_gen] == ["embed", "search", "done"] and no_gen[-1]["generate_ms"] == 0.0


def test_offline_ask_stream_replays_the_recording():
    import json
    import app.live as live
    from app.live import Replay
    from app.results import Saved
    chat = {"q": {"answer": "Earth is tilted [1] so seasons change.", "generate_ms": 900.0, "embed_ms": 8.0,
                  "compare": [], "engines": {"warprag-fused": {"passages": [_pass(3)], "search_ms": 0.9}}}}
    old_env, old_pace = os.environ.get("WARPRAG_RESULTS"), live.REPLAY_WORD_S
    live.REPLAY_WORD_S = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "demo").mkdir()
        (Path(tmp) / "demo" / "chat_cache.json").write_text(json.dumps(chat))
        os.environ["WARPRAG_RESULTS"] = tmp
        try:
            evs = list(Replay(Saved("sift1m")).ask_stream("q", "warprag-fused"))
        finally:
            live.REPLAY_WORD_S = old_pace
            if old_env is None:
                os.environ.pop("WARPRAG_RESULTS", None)
            else:
                os.environ["WARPRAG_RESULTS"] = old_env
    st = [e["stage"] for e in evs]
    assert st[:2] == ["embed", "search"] and st[-1] == "done" and "token" in st
    assert evs[-1]["answer"] == chat["q"]["answer"] and all(e.get("replayed") for e in evs)


# ------------------------------------------------------------------ UI-3: animated decision + semantic map
def _layout(G=20, N=200):
    from app import semantic_map as M
    rng = np.random.default_rng(3)
    C = rng.normal(size=(G, 16)).astype(np.float32)
    lo = _list_of()[:N] % G
    return M.build_layout(C, lo, np.bincount(lo, minlength=G), sample=50)


def _close(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(len(a[k]) == len(b[k]) and all(abs(u - v) <= 1 for u, v in zip(a[k], b[k]))
                                        for k in a)


def test_semantic_map_layout():
    from app import semantic_map as M
    lay = _layout()
    assert lay["cxy"].shape == (20, 2) and lay["pxy"].shape == (200, 2) and len(lay["sample"]) == 50
    assert lay["cxy"].min() >= M.MARGIN - 1e-6 and lay["cxy"].max() <= 1 - M.MARGIN + 1e-6
    d = np.linalg.norm(lay["pxy"] - lay["cxy"][_list_of()[:200] % 20], axis=1)
    assert d.max() <= 0.04                                    # every passage sits on its own group's island
    again = _layout()
    assert np.allclose(again["pxy"], lay["pxy"])               # same passage, same place
    star = M.query_xy(lay["cxy"], [4, 9, 1], [1.0, 3.0, 3.5])
    assert np.linalg.norm(np.array(star) - lay["cxy"][4]) < 0.02   # lands at the clearly nearest group
    bg = M.layout_payload(lay)
    assert len(bg["c"]) == 40 and len(bg["p"]) == 100 and all(0 <= v <= M.GRID for v in bg["c"] + bg["p"])


def test_map_query_and_snapshot_roundtrip():
    from app import semantic_map as M
    lay = _layout()
    x = _x()
    x["probes"] = list(range(8))
    x.update(passages={"adaptive": [{"id": 3}, {"id": 150}], "exact": [{"id": 3}]}, exact_ids=[3])
    q = M.query_payload(lay, x, [0.5, 0.5])
    assert q["found"][0][2] == 1 and q["found"][1][2] == 0 and q["m"] == x["m_kernel"] and q["star"] == [500, 500]
    back = M.layout_from_json(M.layout_to_json(lay, [3, 150]))
    assert _close(M.layout_payload(back), M.layout_payload(lay))        # 4-decimal JSON: within one grid step
    assert _close({"f": sum(M.query_payload(back, x, [0.5, 0.5])["found"], [])}, {"f": sum(q["found"], [])})


def test_decision_and_map_payloads():
    from app import widgets as W
    x = _x()
    x["lat_adaptive_ms"] = 1.7
    d = W.decision_payload(x)
    assert d["m"] == x["m_kernel"] and d["vp"] == x["vectors_plain"] and d["pred"][:2] == [None, None]
    assert len(d["sizes"]) == len(d["true"]) == d["P"] and len(d["score"]) == d["P"] - d["p1"] + 1
    assert W.map_payload(None, {"star": [1, 2]}) is None
    assert W.map_payload({"c": [], "p": [], "pg": []}, None) == {"bg": {"c": [], "p": [], "pg": []}, "q": None}
    assert {"decision", "map"} <= set(W.KINDS)


def test_offline_map_background():
    import json
    from app import semantic_map as M
    from app.live import Replay
    from app.results import Saved
    lay = _layout()
    old = os.environ.get("WARPRAG_RESULTS")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "demo").mkdir()
        os.environ["WARPRAG_RESULTS"] = tmp
        try:
            assert Replay(Saved("sift1m")).map_background() is None
            (Path(tmp) / "demo" / "map_layout.json").write_text(json.dumps(M.layout_to_json(lay, [])))
            assert _close(Replay(Saved("sift1m")).map_background(), M.layout_payload(lay))
        finally:
            if old is None:
                os.environ.pop("WARPRAG_RESULTS", None)
            else:
                os.environ["WARPRAG_RESULTS"] = old


# ------------------------------------------------------------------ UI-4: SM playback and the race
def test_timeline_payload_from_real_sm_clocks():
    import json
    import pandas as pd
    from app import widgets as W
    sift = ROOT / "results" / "sift1m"
    if not (sift / "timeline_skewed_naive.csv").is_file():
        return
    n = pd.read_csv(sift / "timeline_skewed_naive.csv")
    c = pd.read_csv(sift / "timeline_skewed_chunked.csv")
    p = W.timeline_payload(n, c, "SIFT1M")
    a, b = p["runs"]
    assert p["sms"] == 40 and len(a["b"]) == 3 * len(n) and len(b["b"]) == 3 * len(c)
    assert a["span"] == n["end_us"].max() and 0 < a["busy"] <= 1 and a["t90"] <= a["span"]
    assert b["busy"] > a["busy"]                        # chunking keeps more SMs busy on the skewed index
    assert all(0 <= sm < 40 for sm in a["b"][0::3])
    assert len(json.dumps(p)) < 200_000                 # small enough to send on every click


def test_race_payload():
    from app import widgets as W
    rows = [{"method": "numpy-flat-cpu", "qps": 120.0, "recall10": 1.0},
            {"method": "warprag-fused", "qps": 9000.0, "recall10": 1.0},
            {"method": "warprag-ivf", "qps": 40000.0, "recall10": float("nan")},
            {"method": "faiss-flat-gpu", "lat_p50_ms": 0.3}]          # other metric: skipped
    p = W.race_payload(rows, "qps", 7)
    assert [r["method"] for r in p["rows"]] == ["numpy-flat-cpu", "warprag-fused", "warprag-ivf"]
    assert p["higher"] and not p["done"] and p["rows"][2]["recall"] is None and p["rows"][1]["ours"]
    assert W.race_payload(rows, "lat_p50_ms", 7, done=True)["rows"][0]["v"] == 0.3


# ------------------------------------------------------------------ UI-5: the crowd and the router
def test_crowd_payload_scales_dots_and_keeps_both_engines():
    from app import widgets as W
    r = Router(_sweep())

    def run(n, mode="auto"):
        c = r.choose(n)
        res = {e: {"batch_ms": v["batch_ms"], "qps": v["qps"], "recall10": v["recall10"]} for e, v in c["estimates"].items()}
        return {"n": n, "mode": mode, "used": c["engine"] if mode == "auto" else mode, "router": c["engine"],
                "results": res, "crossover": r.crossover()}
    small = W.crowd_payload(run(16))
    assert small["dots"] == 16 and small["per_dot"] == 1 and small["used"] == "plain" and not small["forced"]
    big = W.crowd_payload(run(4096))
    assert big["per_dot"] == 12 and big["dots"] * big["per_dot"] >= 4096 and big["dots"] <= W.CROWD_DOTS
    assert big["used"] == "adaptive" and big["engines"]["adaptive"]["ms"] < big["engines"]["plain"]["ms"]
    forced = W.crowd_payload(run(4096, "plain"))
    assert forced["forced"] and forced["used"] == "plain" and forced["router"] == "adaptive"
    assert forced["engines"]["plain"]["label"] == "normal IVF" and forced["crossover"] == 64


# ------------------------------------------------------------------ answer writer: Gemini API (fake client)
class _Model:
    def __init__(self, name, actions=("generateContent",)):
        self.name, self.supported_actions = name, list(actions)


class _FakeGemini:
    """Shaped like google-genai's Client: client.models.list / generate_content / generate_content_stream."""

    def __init__(self, text="Earth is tilted [1].", fail=None, fail_after=None, missing=()):
        outer = self

        class Models:
            def list(self):
                return [_Model("models/gemini-2.5-flash"), _Model("models/gemini-3.5-flash"),
                        _Model("models/gemini-3.5-flash-lite"), _Model("models/gemini-3.5-pro"),
                        _Model("models/gemini-9-flash-embedding", ("embedContent",)),
                        _Model("models/gemini-3.6-flash-preview")]

            def generate_content(self, model, contents, config):
                outer.calls.append((model, contents, config))
                if model in outer.missing:
                    raise RuntimeError(f"404 NOT_FOUND: models/{model} is not found")
                if outer.fail:
                    raise outer.fail
                return type("R", (), {"text": outer.text})()

            def generate_content_stream(self, model, contents, config):
                outer.calls.append((model, contents, config))
                if model in outer.missing:
                    raise RuntimeError(f"404 NOT_FOUND: models/{model} is not found")
                for i, w in enumerate(outer.text.split(" ")):
                    if outer.fail and (outer.fail_after is None or i >= outer.fail_after):
                        raise outer.fail
                    yield type("C", (), {"text": w + " "})()
                yield type("C", (), {"text": None})()          # blocked / empty chunks are skipped

        self.models, self.text, self.fail, self.fail_after, self.calls = Models(), text, fail, fail_after, []
        self.missing = set(missing)


class _Local:
    kind, name = "local", "Qwen2.5-0.5B-Instruct (local GPU)"

    def answer(self, q, p):
        return "local answer", 900.0

    def answer_stream(self, q, p):
        yield "local "
        yield "answer"


def test_newest_stable_flash_model_is_picked():
    from rag.generate import GEMINI_FALLBACK_MODEL, pick_gemini_model
    assert pick_gemini_model(_FakeGemini().models.list()) == "gemini-3.5-flash"   # not lite / pro / preview / embedding
    assert pick_gemini_model([]) == GEMINI_FALLBACK_MODEL
    assert pick_gemini_model(["models/gemini-2.0-flash-001", "models/gemini-2.5-flash"]) == "gemini-2.5-flash"


def test_gemini_answers_and_streams_with_the_rag_prompt():
    from rag.generate import SYSTEM_PROMPT, GeminiGenerator
    fake = _FakeGemini()
    g = GeminiGenerator(client=fake)
    assert g.model == "gemini-flash-latest" and g.kind == "api"          # Gemini Flash is the main writer
    assert g.name == "Gemini Flash (gemini-flash-latest, API)"
    text, ms = g.answer("Why seasons?", [{"title": "Season", "text": "Tilt."}])
    model, contents, config = fake.calls[-1]
    assert text == "Earth is tilted [1]." and ms >= 0 and model == "gemini-flash-latest"
    assert "[1] Season: Tilt." in contents and contents.endswith("Question: Why seasons?")
    sysmsg = config["system_instruction"] if isinstance(config, dict) else config.system_instruction
    assert sysmsg == SYSTEM_PROMPT
    assert "".join(g.answer_stream("q", [])).strip() == "Earth is tilted [1]."
    assert GeminiGenerator(model="gemini-x", client=fake).model == "gemini-x"


def test_flash_alias_missing_switches_once_to_a_listed_flash():
    from rag.generate import GeminiGenerator
    g = GeminiGenerator(client=_FakeGemini(missing={"gemini-flash-latest"}))
    assert g.answer("q", [])[0] == "Earth is tilted [1]." and g.model == "gemini-3.5-flash"
    s = GeminiGenerator(client=_FakeGemini(missing={"gemini-flash-latest"}))
    assert "".join(s.answer_stream("q", [])).strip() == "Earth is tilted [1]." and s.model == "gemini-3.5-flash"
    both = GeminiGenerator(client=_FakeGemini(missing={"gemini-flash-latest", "gemini-3.5-flash"}))
    try:                                                    # only one switch: a second miss is a real error
        both.answer("q", [])
        raise AssertionError("expected the second miss to raise")
    except RuntimeError as e:
        assert "gemini-3.5-flash" in str(e)
    other = GeminiGenerator(client=_FakeGemini(fail=RuntimeError("quota exceeded")))
    try:                                                    # other errors are not treated as a missing model
        other.answer("q", [])
        raise AssertionError("expected quota error")
    except RuntimeError:
        assert other.model == "gemini-flash-latest"


def test_api_failures_never_break_the_answer():
    from rag.generate import FallbackGenerator, GeminiGenerator
    down = GeminiGenerator(client=_FakeGemini(fail=RuntimeError("quota exceeded")))
    alone = FallbackGenerator(down)
    text, ms = alone.answer("q", [])
    assert "answer service failed" in text and "quota exceeded" in text and ms == 0.0 and alone.last_error
    assert "answer service failed" in "".join(alone.answer_stream("q", []))
    backed = FallbackGenerator(down, _Local())
    assert backed.answer("q", [])[0].startswith("local answer (written by the backup model")
    assert "".join(backed.answer_stream("q", [])).startswith("local answer")
    mid = FallbackGenerator(GeminiGenerator(client=_FakeGemini(fail=RuntimeError("reset"), fail_after=2)), _Local())
    out = "".join(mid.answer_stream("q", []))
    assert out.startswith("Earth is ") and out.endswith("(answer interrupted)")   # no mixing of two writers


def test_writer_choice():
    import rag.generate as G
    old = (G.Generator, G.GeminiGenerator, os.environ.pop("GEMINI_API_KEY", None), os.environ.pop("GOOGLE_API_KEY", None))
    G.Generator = lambda name=G.DEFAULT_MODEL: _Local()
    G.GeminiGenerator = lambda model=None: type("Gem", (), {"kind": "api", "name": "gemini-3.5-flash (Gemini API)"})()
    try:
        assert isinstance(G.make_generator("auto"), _Local)                 # no key: local model
        os.environ["GEMINI_API_KEY"] = "test"
        gen = G.make_generator("auto")
        assert isinstance(gen, G.FallbackGenerator) and gen.kind == "api" and gen.fallback is None
        assert G.make_generator("gemini", backup=True).fallback is not None
        assert isinstance(G.make_generator("qwen"), _Local)
        def broken(model=None):
            raise ValueError("no SDK")
        G.GeminiGenerator = broken
        assert isinstance(G.make_generator("gemini"), _Local)                # API unusable: local model
        try:
            G.make_generator("gpt")
            raise AssertionError("unknown writer accepted")
        except ValueError:
            pass
    finally:
        G.Generator, G.GeminiGenerator = old[0], old[1]
        os.environ.pop("GEMINI_API_KEY", None)
        if old[2]:
            os.environ["GEMINI_API_KEY"] = old[2]
        if old[3]:
            os.environ["GOOGLE_API_KEY"] = old[3]


def test_answers_are_written_outside_the_gpu_lock():
    lab = _lab(_Overlap())
    held = []

    class Slow:
        name = "gemini-3.5-flash (Gemini API)"

        def answer(self, q, p):
            held.append(lab.gpu._is_owned())
            return "ok [1]", 1200.0

    lab.rag.generator = Slow()
    lab._retrieve = lambda q, e, k: {"embed_ms": 9.0, "search_ms": 0.8, "passages": [], "inspect": {},
                                     "n_passages": 10, "engine": e}
    r = lab.ask("q", "warprag-fused", 5, generate=True)
    assert r["answer"] == "ok [1]" and r["total_ms"] == 9.0 + 0.8 + 1200.0 and held == [False]
    assert lab.llm_label == "gemini-3.5-flash (Gemini API)"
    lab.rag.generator = None
    assert lab.llm_label == "answer writing off"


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
