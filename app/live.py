"""What the dashboard runs: LiveLab measures on the GPU, Replay serves the saved snapshot.

Both expose the same methods, so every tab works in both modes:
    ask, compare, race, timeline, quality, recall_curve, questions, engines.

The live corpus is the RAG one: ~100k Simple-Wikipedia passages, 384-d embeddings
(rag/build_corpus.py, rag/embed.py). Queries for the race and the recall curve are
corpus vectors with small noise added (seeded), so every engine answers the same set.

Every GPU call of LiveLab holds one re-entrant lock (LiveLab.gpu, see gpu_locked), so tabs and
users sharing the dashboard never run on the GPU at the same time or overwrite each other's state.
"""
from __future__ import annotations

import functools
import threading
import time

import numpy as np
import pandas as pd

NPROBES = (1, 2, 4, 8, 16, 32, 64)
CHAT_ENGINES = ("warprag-fused", "warprag-ivf", "faiss-flat-gpu", "torch-flat-gpu")
RACE_ORDER = ("numpy-flat-cpu", "torch-flat-gpu", "faiss-flat-gpu", "faiss-ivf-gpu",
              "warprag-twostep", "warprag-fused", "warprag-ivf")
IVF_NLIST, IVF_NPROBE, CHUNK = 256, 16, 128
RACE_BATCH, RACE_QUERIES, CPU_QUERIES = 256, 1024, 256
LAT_CALLS, CPU_LAT_CALLS = 100, 15


def _wall_ms(fn, repeat: int) -> np.ndarray:
    from bench.timer import synchronize

    out = []
    for _ in range(repeat):
        synchronize()
        t0 = time.perf_counter()
        fn()
        synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return np.asarray(out)


def _ids(a) -> np.ndarray:
    """GPU or CPU array -> numpy."""
    from baselines.common import to_numpy

    return np.asarray(to_numpy(a))


def gpu_locked(fn):
    """Run a LiveLab method while holding the lab's GPU lock.

    Gradio's queue limits concurrency per event, not per GPU: two tabs (or two phones) can call the lab
    at the same time, and engines keep per-call state (AdaptiveIVF.last_m, last_profile, timelines).
    One re-entrant lock for every GPU call keeps one request's state from leaking into another's.
    Not for generators: a generator may be resumed on another thread, so it takes the lock per step."""
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        with self.gpu:
            return fn(self, *args, **kwargs)
    return run


class LiveLab:
    live = True

    def __init__(self, use_llm: bool = True):
        from rag.pipeline import RAGPipeline

        self.gpu = threading.RLock()  # see gpu_locked; also taken by other GPU users of this lab
        self.rag = RAGPipeline(use_llm=use_llm)
        self.n = len(self.rag.passages)
        self.dim = int(self.rag.emb.shape[1])
        self._engines = [e for e in CHAT_ENGINES if e in self.rag.available_engines()]
        self._q = None
        self._gt = None
        self._ivf_variants: dict = {}
        self._curve = None
        self._race_engines: dict = {}

    # ---------------------------------------------------------------- basics
    def label(self) -> str:
        try:
            import cupy as cp
            name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        except Exception:
            name = "GPU"
        return f"{name} · {self.n:,} Wikipedia passages"

    def engines(self) -> list[str]:
        return list(self._engines)

    def questions(self) -> list[str]:
        from app.snapshot import CANDIDATES
        from app.results import Saved

        q = Saved().snapshot("questions.json")
        validated = [r["question"] for r in q["questions"] if r.get("validated")] if q else []
        return validated + [c for c in CANDIDATES if c not in validated]

    def _passages(self, I, D) -> list[dict]:
        ids, ds = _ids(I)[0], _ids(D)[0]
        return [{**self.rag.passages[int(i)], "distance": float(d)} for i, d in zip(ids, ds) if i >= 0]

    # ---------------------------------------------------------------- 1 · ask
    @gpu_locked
    def ask(self, question: str, engine: str, k: int = 5, generate: bool = True) -> dict:
        r = self.rag.retrieve(question, engine, k)
        if generate and self.rag.generator is not None:
            r["answer"], r["generate_ms"] = self.rag.generator.answer(question, r["passages"])
        else:
            r["answer"], r["generate_ms"] = "(answer generation is off)", 0.0
        r["total_ms"] = r["embed_ms"] + r["search_ms"] + r["generate_ms"]
        r["n_passages"], r["engine"] = self.n, engine
        return r

    @gpu_locked
    def compare(self, question: str, k: int = 5) -> list[dict]:
        from baselines.common import to_device
        from rag.embed import embed_query

        q = embed_query(question)
        rows = []
        for name in self._engines:
            s = self.rag.engine(name)
            qd = to_device(q) if s.device == "cuda" else q
            s.search(qd, k)
            rows.append({"method": name, "search_ms": float(np.median(_wall_ms(lambda: s.search(qd, k), 7)))})
        return rows

    # ---------------------------------------------------------------- shared query set
    @gpu_locked
    def queries(self) -> np.ndarray:
        if self._q is None:
            rng = np.random.default_rng(7)
            base = self.rag.emb[rng.choice(self.n, RACE_QUERIES, replace=False)]
            q = base + rng.normal(0, 0.03, base.shape).astype(np.float32)
            self._q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
        return self._q

    @gpu_locked
    def ground_truth(self, k: int = 10) -> np.ndarray:
        if self._gt is None:
            from baselines.common import to_device

            s = self.rag.engine("warprag-fused")  # exact; agrees with NumPy to float rounding
            _, I = s.search(to_device(self.queries()), k)
            self._gt = _ids(I)
        return self._gt

    # ---------------------------------------------------------------- 2 · race
    @gpu_locked
    def _race_engine(self, name: str):
        if name in self.rag.engines:
            return self.rag.engines[name]
        if name not in self._race_engines:
            if name == "numpy-flat-cpu":
                from baselines.numpy_bf import NumpyBruteForce
                s = NumpyBruteForce()
            elif name == "faiss-ivf-gpu":
                from baselines.faiss_bf import FaissIVF
                s = FaissIVF(IVF_NLIST, IVF_NPROBE, gpu=True)
            else:
                s = self.rag.engine(name)
                self._race_engines[name] = s
                return s
            s.build(self.rag.emb)
            self._race_engines[name] = s
        return self._race_engines[name]

    def race(self, kind: str):
        """Generator of (rows so far, status, total). kind: 'throughput' or 'latency'.
        Each engine is measured under the GPU lock; the lock is released before every yield."""
        Q, gt = self.queries(), self.ground_truth()
        names = list(RACE_ORDER)
        rows: list[dict] = []
        for name in names:
            yield rows, f"Measuring **{name}** …", len(names)
            try:
                rows.append(self._race_one(name, kind, Q, gt))
            except Exception as e:  # e.g. FAISS missing
                yield rows, f"Skipped {name}: {e}", len(names)
        yield rows, f"Done: {len(rows)} engines, {self.n:,} passages, {self.dim}-d vectors.", len(names)

    @gpu_locked
    def _race_one(self, name: str, kind: str, Q: np.ndarray, gt: np.ndarray, k: int = 10) -> dict:
        """One engine's row of the race (throughput or latency)."""
        from baselines.common import to_device
        from bench.ground_truth import recall_at_k

        s = self._race_engine(name)
        if hasattr(s, "set_nprobe"):
            s.set_nprobe(IVF_NPROBE)
        cpu = s.device != "cuda"
        nq = CPU_QUERIES if cpu else RACE_QUERIES
        Qd = Q[:nq] if cpu else to_device(Q[:nq])
        if kind == "throughput":
            def run():
                out = []
                for i in range(0, nq, RACE_BATCH):
                    out.append(_ids(s.search(Qd[i:i + RACE_BATCH], k)[1]))
                return np.concatenate(out)
            I = run()
            ms = float(np.median(_wall_ms(run, 2 if cpu else 5)))
            return {"method": name, "qps": nq / (ms / 1e3), "recall10": recall_at_k(I, gt[:nq], k),
                    "n_queries": nq, "batch": RACE_BATCH}
        calls = CPU_LAT_CALLS if cpu else LAT_CALLS
        for i in range(3):
            s.search(Qd[i:i + 1], k)
        ms = np.asarray([_wall_ms(lambda: s.search(Qd[i % nq:i % nq + 1], k), 1)[0] for i in range(calls)])
        return {"method": name, "lat_p50_ms": float(np.percentile(ms, 50)),
                "lat_p99_ms": float(np.percentile(ms, 99)), "calls": calls}

    # ---------------------------------------------------------------- 3 · SM timeline
    @gpu_locked
    def _ivf(self, clustering: str):
        if clustering not in self._ivf_variants:
            from engine.ivf import CudaIVF

            s = CudaIVF(nlist=IVF_NLIST, nprobe=IVF_NPROBE, niter=20 if clustering == "kmeans" else 0)
            s.build(self.rag.emb)
            self._ivf_variants[clustering] = s
        return self._ivf_variants[clustering]

    @gpu_locked
    def timeline(self, clustering: str, batch: int = 64) -> dict:
        from baselines.common import to_device
        from instrument.timeline import to_frame

        base = self._ivf(clustering)
        Q = to_device(self.queries()[:batch])
        out = {}
        for mode, s in (("naive", base.with_mode("naive")), ("chunked", base.with_mode("chunked", CHUNK))):
            s.search(Q, 10, instrument=True)  # warm-up (compile)
            s.search(Q, 10, instrument=True)
            out[mode] = to_frame(s.last_timeline)
        out["sizes"] = base.list_sizes
        return out

    # ---------------------------------------------------------------- 4 · speed vs accuracy
    @gpu_locked
    def quality(self, question: str, nprobe: int, k: int = 5, generate: bool = True) -> dict:
        from baselines.common import to_device
        from rag.embed import embed_query

        qd = to_device(embed_query(question))
        exact = self.rag.engine("warprag-fused")
        De, Ie = exact.search(qd, k)
        ivf = self._ivf("kmeans")
        Di, Ii = ivf.search(qd, k, nprobe=nprobe)
        ms = float(np.median(_wall_ms(lambda: ivf.search(qd, k, nprobe=nprobe), 9)))
        ex, got = self._passages(Ie, De), self._passages(Ii, Di)
        ex_ids = {p["id"] for p in ex}
        r = {"question": question, "nprobe": nprobe, "exact": ex, "ivf": got, "search_ms": ms,
             "recall": len(ex_ids & {p["id"] for p in got}) / max(len(ex), 1), "answer": "", "generate_ms": 0.0}
        if generate and self.rag.generator is not None:
            r["answer"], r["generate_ms"] = self.rag.generator.answer(question, got)
        return r

    @gpu_locked
    def recall_curve(self) -> pd.DataFrame:
        if self._curve is None:
            from baselines.common import to_device
            from bench.ground_truth import recall_at_k

            n = 512
            Q, gt = self.queries()[:n], self.ground_truth()[:n]
            Qd = to_device(Q)
            ivf = self._ivf("kmeans")
            rows = []
            for p in NPROBES:
                I = _ids(ivf.search(Qd, 10, nprobe=p)[1])
                one = Qd[:1]
                ivf.search(one, 10, nprobe=p)
                ms = float(np.median(_wall_ms(lambda: ivf.search(one, 10, nprobe=p), 30)))
                rows.append({"nprobe": p, "recall10": recall_at_k(I, gt, 10), "search_ms": ms, "n_queries": n})
            self._curve = pd.DataFrame(rows)
        return self._curve


class Replay:
    """Offline mode: the same calls, answered from results/demo/ (written by app/snapshot.py)."""
    live = False

    def __init__(self, saved):
        self.saved = saved
        self.chat = saved.snapshot("chat_cache.json") or {}
        self.qual = saved.snapshot("quality_cache.json") or {}
        self.race_data = saved.snapshot("race.json") or {}
        self.qmeta = saved.snapshot("questions.json") or {}
        self.n = int(self.qmeta.get("n_passages", 0))

    def available(self) -> bool:
        return bool(self.chat or self.race_data)

    def label(self) -> str:
        when = self.qmeta.get("created", "")
        return f"snapshot of {self.qmeta.get('gpu', 'GPU')} run {when}".strip()

    def engines(self) -> list[str]:
        first = next(iter(self.chat.values()), {})
        return [e for e in CHAT_ENGINES if e in first.get("engines", {})]

    def chat_questions(self) -> list[str]:
        return list(self.chat)

    def questions(self) -> list[str]:
        return list(self.qual)

    def ask(self, question: str, engine: str, k: int = 5, generate: bool = True) -> dict:
        c = self.chat.get(question)
        if not c:
            raise KeyError("Offline mode: pick one of the saved questions.")
        e = c["engines"].get(engine) or next(iter(c["engines"].values()))
        r = {"passages": e["passages"][:k], "embed_ms": c["embed_ms"], "search_ms": e["search_ms"],
             "answer": c["answer"] if generate else "(answer generation is off)",
             "generate_ms": c["generate_ms"] if generate else 0.0, "n_passages": self.n, "engine": engine}
        r["total_ms"] = r["embed_ms"] + r["search_ms"] + r["generate_ms"]
        return r

    def compare(self, question: str, k: int = 5) -> list[dict]:
        return self.chat.get(question, {}).get("compare", [])

    def race(self, kind: str):
        rows = self.race_data.get(kind, [])
        for i in range(len(rows) + 1):
            if i < len(rows):
                yield rows[:i], f"Replaying saved run: **{rows[i]['method']}** …", len(rows)
                time.sleep(0.45)
        yield rows, f"Replayed the saved race ({self.race_data.get('note', '')}).", len(rows)

    def timeline(self, clustering: str, batch: int = 64) -> dict | None:
        n = self.saved.snapshot(f"timeline_live_{clustering}_naive.csv")
        c = self.saved.snapshot(f"timeline_live_{clustering}_chunked.csv")
        if n is None or c is None:
            return None
        sizes = self.saved.snapshot(f"list_sizes_live_{clustering}.csv")
        return {"naive": n, "chunked": c, "sizes": None if sizes is None else sizes["size"].to_numpy()}

    def quality(self, question: str, nprobe: int, k: int = 5, generate: bool = True) -> dict:
        q = self.qual.get(question)
        if not q:
            raise KeyError("Offline mode: pick one of the saved questions.")
        r = dict(q["by_nprobe"][str(nprobe)])
        r.update({"question": question, "nprobe": nprobe, "exact": q["exact"]})
        if not generate:
            r["answer"] = ""
        return r

    def recall_curve(self) -> pd.DataFrame | None:
        return self.saved.snapshot("recall_curve.csv")
