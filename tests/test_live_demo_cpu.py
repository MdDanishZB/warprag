"""Live demo: the parts that need no GPU (GPU lock; later phases add explorer, router, audience tests).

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

from app.live import LiveLab  # noqa: E402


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
