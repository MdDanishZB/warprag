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
import uuid
from collections import OrderedDict

import numpy as np
import pandas as pd

NPROBES = (1, 2, 4, 8, 16, 32, 64)
CHAT_ENGINES = ("warprag-fused", "warprag-ivf", "warprag-ivf-adaptive", "faiss-flat-gpu", "torch-flat-gpu")
IVF_ENGINES = ("warprag-ivf", "warprag-ivf-adaptive")
RACE_ORDER = ("numpy-flat-cpu", "torch-flat-gpu", "faiss-flat-gpu", "faiss-ivf-gpu",
              "warprag-twostep", "warprag-fused", "warprag-ivf")
IVF_NLIST, IVF_NPROBE, CHUNK = 256, 16, 128
RACE_BATCH, RACE_QUERIES, CPU_QUERIES = 256, 1024, 256
LAT_CALLS, CPU_LAT_CALLS = 100, 15
LIBRARY_NAME, MAX_UPLOADS, KB_TIMING = "library", 2, 7  # saved library name; uploads kept on the GPU
EXPLAIN_TIMING, EXPLORER_SQUAD, CROWD_REPEAT = 20, 10, 3
STREAM_EVERY, REPLAY_WORD_S = 0.06, 0.03  # s between streamed answer updates; replay pace per word  # batch-1 timing repeats; SQuAD test questions offered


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


def load_router():
    """Router from the saved sweep (results/rag/router_sweep.csv), or None if it was never measured."""
    from app.router import Router
    from bench.router_sweep import sweep_path

    p = sweep_path()
    return Router(pd.read_csv(p)) if p.is_file() else None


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

    def __init__(self, use_llm: bool = True, llm: str = "auto", llm_model: str | None = None,
                 llm_backup: bool = False):
        from rag.pipeline import RAGPipeline

        self.gpu = threading.RLock()  # see gpu_locked; also taken by other GPU users of this lab
        self.rag = RAGPipeline(use_llm=use_llm, llm_name=llm_model, llm=llm, llm_backup=llm_backup)
        self.n = len(self.rag.passages)
        self.dim = int(self.rag.emb.shape[1])
        self._engines = [e for e in CHAT_ENGINES if e in self.rag.available_engines()]
        self._q = None
        self._gt = None
        self._ivf_variants: dict = {}
        self._curve = None
        self._race_engines: dict = {}
        self._uploads: OrderedDict = OrderedDict()  # upload id -> KnowledgeBase (per browser session)
        self.library = None                         # knowledge base 2: books indexed with rag.library build
        try:
            from rag.library import load_kb

            kb = load_kb(LIBRARY_NAME)
            if kb is not None:
                self.library = self._attach(kb)
        except Exception as e:  # noqa: BLE001 - the Wikipedia demo must start even if the library is broken
            print(f"Library knowledge base not loaded ({type(e).__name__}: {e})")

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
    @property
    def llm_label(self) -> str:
        """Which model writes the answers (shown in the Ask tab and the system check)."""
        g = self.rag.generator
        return "answer writing off" if g is None else getattr(g, "name", "language model")

    def _write(self, question: str, passages: list[dict], generate: bool) -> tuple[str, float]:
        """The answer, written OUTSIDE the GPU lock: it touches no engine state, and an API call can take
        seconds, which must not block other users' searches."""
        if generate and self.rag.generator is not None:
            return self.rag.generator.answer(question, passages)
        return "(answer generation is off)", 0.0

    def ask(self, question: str, engine: str, k: int = 5, generate: bool = True) -> dict:
        r = self._retrieve(question, engine, k)  # GPU lock held only for embedding + search + inspection
        r["answer"], r["generate_ms"] = self._write(question, r["passages"], generate)
        r["total_ms"] = r["embed_ms"] + r["search_ms"] + r["generate_ms"]
        return r

    @gpu_locked
    def _retrieve(self, question: str, engine: str, k: int) -> dict:
        """Embed + search + inspection under the GPU lock (the first half of ask / ask_stream)."""
        r = self.rag.retrieve(question, engine, k)
        r["inspect"] = self._inspect(question, engine, r["passages"], k)
        r["n_passages"], r["engine"] = self.n, engine
        return r

    def ask_stream(self, question: str, engine: str, k: int = 5, generate: bool = True):
        """The Ask tab, stage by stage: {'stage': 'embed'|'search'|'token'|'done', ...} events with real timings.
        Retrieval holds the GPU lock; the answer is written outside it (it touches no engine state), streamed
        piece by piece and throttled to about STREAM_EVERY seconds between events."""
        r = self._retrieve(question, engine, k)
        yield {"stage": "embed", "embed_ms": r["embed_ms"]}
        yield {"stage": "search", **{kk: r[kk] for kk in ("search_ms", "passages", "inspect", "n_passages", "engine")}}
        gen = self.rag.generator if generate else None
        if gen is None:
            yield {"stage": "done", "answer": "(answer generation is off)", "generate_ms": 0.0}
            return
        t0 = last = time.perf_counter()
        text = ""
        for piece in gen.answer_stream(question, r["passages"]):
            text += piece
            now = time.perf_counter()
            if now - last >= STREAM_EVERY:
                last = now
                yield {"stage": "token", "text": text, "generate_ms": (now - t0) * 1e3}
        yield {"stage": "done", "answer": text.strip(), "generate_ms": (time.perf_counter() - t0) * 1e3}

    def _inspect(self, question: str, engine: str, passages: list[dict], k: int) -> dict:
        """Retrieval inspection for the Ask tab: exact top-k (fused brute force) and, for IVF engines,
        the group each passage came from and how many groups this question searched (app.explain.inspect).
        Called inside ask (GPU lock held), right after the engine's search."""
        try:
            from app import explain as X
            from baselines.common import to_device
            from rag.embed import embed_query

            fused = self.rag.engine("warprag-fused")
            qd = to_device(embed_query(question))
            exact = _ids(fused.search(qd, k)[1])[0]
            if engine not in IVF_ENGINES:
                return X.inspect(passages, exact)
            s = self.rag.engine(engine)
            if engine == "warprag-ivf-adaptive":
                scanned, probes, total = int(s.last_m[0]), _ids(s.base.probe(qd, s.P))[0], s.base.nlist
            else:
                scanned = int(s.nprobe)
                probes, total = _ids(s.probe(qd, scanned))[0], s.nlist
            return X.inspect(passages, exact, self._list_of(engine), probes, scanned, total)
        except Exception as e:  # noqa: BLE001 - inspection is extra; never break the answer
            return {"error": f"{type(e).__name__}: {e}"}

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


    # ---------------------------------------------------------------- 5 · adaptive search explorer
    def explorer_questions(self) -> list[str]:
        """Demo questions, then a few SQuAD test questions (the adaptive model never trained on them)."""
        from app.snapshot import CANDIDATES

        out = list(CANDIDATES)
        try:
            import json
            from rag.queries import queries_paths

            with queries_paths()["meta"].open() as f:
                test = [json.loads(line)["question"] for line in f][:EXPLORER_SQUAD]
            out += [q for q in test if q not in out]
        except (OSError, KeyError, ValueError):
            pass
        return out

    def adaptive_defaults(self) -> dict:
        """λ values of the saved sweep (cheapest first), the model's λ for recall 0.95, and the normal-IVF
        nprobe that reaches that recall on the test questions (from results/rag; fallbacks if missing)."""
        if getattr(self, "_adef", None) is None:
            from app.results import adaptive_headline, load_adaptive

            eng = self.rag.engine("warprag-ivf-adaptive")
            lam95 = float(eng.policy.lam)
            lams, nprobe = [], 32
            a = load_adaptive("rag")
            if a is not None:
                lams = sorted(float(x) for x in a.at(a.big, "gain")["param"].unique())[::-1]
                nprobe = int(adaptive_headline(a).get("plain_nprobe") or nprobe)
            if not lams:
                lams = [float(x) for x in np.geomspace(1e-2, 1e-6, 15)]
            self._adef = {"lams": lams, "lam95": lam95, "plain_nprobe": nprobe}
        return self._adef

    def _list_of(self, engine: str = "warprag-ivf-adaptive") -> np.ndarray:
        """(N,) IVF group of every passage in that engine's index (cached per engine)."""
        cache = self.__dict__.setdefault("_lovs", {})
        if engine not in cache:
            import cupy as cp

            from engine.adaptive import row_lists

            b = self.rag.engine(engine)
            b = getattr(b, "base", b)  # AdaptiveIVF shares a CudaIVF
            out = cp.empty(b.ids.shape[0], dtype=cp.int32)
            out[b.ids] = row_lists(b.list_off, b.ids.shape[0]).astype(cp.int32)
            cache[engine] = _ids(out)
        return cache[engine]

    @gpu_locked
    def explain(self, question: str, lam: float | None = None, k: int = 10, show: int = 5) -> dict:
        """One question through adaptive IVF, with the decision laid open (app/explain.py).

        1. Decision path: coarse + round 1 (AdaptiveIVF.context), then the model's predicted neighbours
           per candidate group (pair features -> tree kernel, the unfused path of Gain) and the cost rule.
        2. The real search with the fused policy kernel; its budget (last_m) must equal step 1's.
        3. Exact top-k (fused brute force) -> the oracle; normal IVF at the nprobe reaching recall 0.95.
        4. Batch-1 latency of the production paths only (the explanation itself is never timed)."""
        import cupy as cp

        from app import explain as X
        from baselines.common import to_device
        from engine import ops
        from rag.embed import embed_query

        d = self.adaptive_defaults()
        base_eng = self.rag.engine("warprag-ivf-adaptive")
        pol = base_eng.policy.with_lam(d["lam95"] if lam is None else lam)
        eng = base_eng.with_policy(pol)
        qd = to_device(embed_query(question))

        ctx = eng.context(qd, pol.k)                       # 1. what the policy sees
        Xp = ctx.pair_X()
        pred = cp.clip(ops.tree_predict(Xp.reshape(-1, Xp.shape[2]), pol.trees), 0, 10)
        D, I = eng.search(qd, k)                           # 2. the real search (fused policy kernel)
        m_kernel = int(eng.last_m[0])
        De, Ie = self.rag.engine("warprag-fused").search(qd, k)   # 3. exact
        ivf, nprobe = eng.base, d["plain_nprobe"]
        Dp, Ip = ivf.search(qd, k, nprobe=nprobe)

        exact_ids, ad_ids, plain_ids = _ids(Ie)[0], _ids(I)[0], _ids(Ip)[0]
        probes = _ids(ctx.probes)[0]
        x = X.build(probes=probes, sizes=_ids(ctx.sizes_r)[0], pred=_ids(pred), lam=pol.lam, p1=eng.p1,
                    m_kernel=m_kernel, exact_ids=exact_ids, list_of=self._list_of(), adaptive_ids=ad_ids,
                    plain_ids=plain_ids, plain_nprobe=nprobe)
        x["lat_adaptive_ms"] = float(np.median(_wall_ms(lambda: eng.search(qd, k), EXPLAIN_TIMING)))  # 4.
        x["lat_plain_ms"] = float(np.median(_wall_ms(lambda: ivf.search(qd, k, nprobe=nprobe), EXPLAIN_TIMING)))
        x["question"], x["verdict"] = question, X.verdict(x)
        rank_of = {int(g): r for r, g in enumerate(probes)}
        lov = self._list_of()

        def passages(Iq, Dq):
            out = self._passages(Iq[:, :show], Dq[:, :show])
            for p in out:
                r = rank_of.get(int(lov[p["id"]]))
                p["group_rank"] = None if r is None else r + 1
            return out

        x["passages"] = {"adaptive": passages(I, D), "plain": passages(Ip, Dp), "exact": passages(Ie, De)}
        x["exact_ids"] = [int(i) for i in exact_ids[:show]]
        try:  # where the question lands on the map (Try adaptive search); the explanation never depends on it
            from app import semantic_map as M
            lay = self.map_layout()
            x["map"] = M.query_payload(lay, x, M.query_xy(lay["cxy"], probes, _ids(ctx.dc)[0]))
        except Exception as e:  # noqa: BLE001
            x["map"] = None
            print(f"map position skipped ({type(e).__name__}: {e})")
        return x

    @gpu_locked
    def map_layout(self) -> dict:
        """The semantic map of this session's IVF index (app/semantic_map.py), built once (~2 s)."""
        if getattr(self, "_map", None) is None:
            from app import semantic_map as M

            base = self.rag.engine("warprag-ivf-adaptive").base
            sizes = np.diff(_ids(base.list_off))
            self._map = M.build_layout(_ids(base.centroids), self._list_of("warprag-ivf-adaptive"), sizes)
        return self._map

    def map_background(self) -> dict | None:
        from app import semantic_map as M
        try:
            return M.layout_payload(self.map_layout())
        except Exception as e:  # noqa: BLE001 - the map is extra; the explorer works without it
            print(f"semantic map unavailable ({type(e).__name__}: {e})")
            return None


    # ---------------------------------------------------------------- 6 · your documents (knowledge base 2)
    def _attach(self, kb):
        """Give a knowledge base its GPU searcher: WarpRAG fused exact search (no index to train)."""
        from engine.fused import CudaFusedBruteForce

        t0 = time.perf_counter()
        eng = CudaFusedBruteForce()
        eng.build(kb.emb)
        from bench.timer import synchronize
        synchronize()
        kb.timings["gpu_build_s"] = time.perf_counter() - t0
        kb.engine = eng
        return kb

    def library_info(self) -> dict | None:
        return None if self.library is None else {**self.library.summary(), "doc_list": self.library.docs}

    @gpu_locked
    def kb_upload(self, path: str) -> tuple[str, dict]:
        """Index one uploaded document (live, within rag.library.UPLOAD_LIMITS); returns (upload id, summary).
        Keeps the MAX_UPLOADS most recent uploads on the GPU; older ones must be uploaded again."""
        from rag.library import UPLOAD_LIMITS, build_kb

        kb = self._attach(build_kb("upload", [path], limits=UPLOAD_LIMITS))
        uid = uuid.uuid4().hex
        self._uploads[uid] = kb
        while len(self._uploads) > MAX_UPLOADS:
            self._uploads.popitem(last=False)
        return uid, {**kb.summary(), "doc_list": kb.docs}

    def _kb(self, which: str):
        if which == "library":
            if self.library is None:
                raise KeyError("No library is loaded: build it with python -m rag.library build (see the notebook).")
            return self.library
        kb = self._uploads.get(which)
        if kb is None:
            raise KeyError("That upload is no longer on the GPU (only the latest uploads are kept): upload it again.")
        self._uploads.move_to_end(which)
        return kb

    def kb_ask(self, which: str, question: str, k: int = 5, generate: bool = True) -> dict:
        """Ask a knowledge base ('library' or an upload id): embed, exact GPU search, answer from the passages."""
        r = self._kb_search(which, question, k)  # under the GPU lock
        r["answer"], r["generate_ms"] = self._write(question, r["passages"], generate)
        r["total_ms"] = r["embed_ms"] + r["search_ms"] + r["generate_ms"]
        return r

    @gpu_locked
    def _kb_search(self, which: str, question: str, k: int) -> dict:
        from baselines.common import to_device
        from bench.timer import synchronize
        from rag.embed import embed_query

        kb = self._kb(which)
        k = max(1, min(int(k), kb.n))
        t0 = time.perf_counter()
        qd = to_device(embed_query(question))
        synchronize()
        embed_ms = (time.perf_counter() - t0) * 1e3
        D, I = kb.engine.search(qd, k)
        search_ms = float(np.median(_wall_ms(lambda: kb.engine.search(qd, k), KB_TIMING)))
        ids, ds = _ids(I)[0], _ids(D)[0]
        passages = [{**kb.passages[int(i)], "distance": float(d)} for i, d in zip(ids, ds) if i >= 0]
        return {"passages": passages, "embed_ms": embed_ms, "search_ms": search_ms, "n_passages": kb.n,
                "engine": "warprag-fused", "kb": kb.summary()}

    # ---------------------------------------------------------------- 7 · many users: measured router
    def router(self):
        """app.router.Router from results/rag/router_sweep.csv (bench.router_sweep), or None if not measured."""
        if getattr(self, "_router", None) is None:
            self._router = load_router()
        return self._router

    def _crowd_questions(self):
        if getattr(self, "_crowd_q", None) is None:
            from bench.router_sweep import test_questions
            self._crowd_q = test_questions()
        return self._crowd_q

    def _router_engine(self, name: str):
        """The two engines the router chooses between, on the same index (as measured by the sweep)."""
        ad = self.rag.engine("warprag-ivf-adaptive")
        if name == "adaptive":
            return ad
        cache = self.__dict__.setdefault("_plain_by_nprobe", {})
        p = int(self.router().param["plain"])
        if p not in cache:
            s = ad.base.with_mode("chunked")
            s.set_nprobe(p)
            cache[p] = s
        return cache[p]

    @gpu_locked
    def remeasure_router(self) -> dict:
        """Re-run the router sweep on this GPU (quick settings, ~30 s) and switch to the new measurements."""
        from app.router import Router
        from baselines.common import to_device
        from bench.router_sweep import sweep, sweep_path

        q, gt = self._crowd_questions()
        df = sweep(self.rag.engine("warprag-ivf-adaptive"), to_device(q), gt, quick=True)
        df.to_csv(sweep_path(), index=False)
        self._router = Router(df)
        self.__dict__.pop("_plain_by_nprobe", None)
        return {"crossover": self._router.crossover(), "rows": len(df)}

    @gpu_locked
    def crowd(self, n_users: int, mode: str = "auto", question: str | None = None, generate: bool = False,
              k: int = 10, show: int = 5) -> dict:
        """Serve n_users simulated users at once: n SQuAD test questions (never seen in training) as one GPU
        batch, optionally with the presenter's question in row 0. Both engines run on the batch so the router's
        choice can be checked; `mode` 'auto' uses the router's engine, 'plain'/'adaptive' force one.
        Measurements are real (median of CROWD_REPEAT calls, wall clock incl. launch overhead)."""
        from baselines.common import to_device
        from bench.ground_truth import recall_at_k
        from rag.embed import embed_query

        r = self.router()
        if r is None:
            raise KeyError("No router measurements yet: run python -m bench.router_sweep (notebook) or press "
                           "Re-measure.")
        q, gt = self._crowd_questions()
        n = max(1, min(int(n_users), len(q)))
        Q = np.array(q[:n], dtype=np.float32, copy=True)
        own = bool(question and question.strip())
        if own:
            Q[0] = embed_query(question.strip()[:300])[0]
        Qd = to_device(Q)
        choice = r.choose(n)
        use = choice["engine"] if mode == "auto" else mode
        res = {}
        for e in ("plain", "adaptive"):
            s = self._router_engine(e)
            D, I = s.search(Qd, k)                                            # warm-up + results
            ms = float(np.median(_wall_ms(lambda: s.search(Qd, k), CROWD_REPEAT)))
            rows = slice(1 if own else 0, n)
            ids = _ids(I)
            rec = recall_at_k(ids[rows], gt[rows], k) if n > (1 if own else 0) else None
            res[e] = {"batch_ms": ms, "qps": n / (ms / 1e3), "recall10": rec, "D": D, "I": I}
        out = {"n": n, "mode": mode, "used": use, "router": choice["engine"], "reason": choice["reason"],
               "estimates": choice["estimates"], "crossover": r.crossover(), "own_question": own,
               "results": {e: {kk: v for kk, v in x.items() if kk not in ("D", "I")} for e, x in res.items()},
               "params": dict(r.param)}
        if own:
            from app import explain as X
            x = res[use]
            passages = self._passages(x["I"][:1, :show], x["D"][:1, :show])
            exact = _ids(self.rag.engine("warprag-fused").search(Qd[:1], show)[1])[0]
            out["passages"] = X.inspect(passages, exact)["passages"]
            out["exact_ids"] = [int(i) for i in exact]
            if generate and self.rag.generator is not None:
                out["answer"], out["generate_ms"] = self.rag.generator.answer(question, passages)
        return out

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
        self.expl = saved.snapshot("explain_cache.json") or {}  # {question: {"lams": [...], "runs": [...]}}
        self.map_json = saved.snapshot("map_layout.json")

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
        if e.get("inspect"):
            r["inspect"] = e["inspect"]
        r["total_ms"] = r["embed_ms"] + r["search_ms"] + r["generate_ms"]
        return r

    def ask_stream(self, question: str, engine: str, k: int = 5, generate: bool = True):
        """The recorded answer, replayed with the same stages (and written out word by word)."""
        r = self.ask(question, engine, k, generate)
        yield {"stage": "embed", "embed_ms": r["embed_ms"], "replayed": True}
        yield {"stage": "search", "search_ms": r["search_ms"], "passages": r["passages"],
               "inspect": r.get("inspect"), "n_passages": r["n_passages"], "engine": engine, "replayed": True}
        if not generate:
            yield {"stage": "done", "answer": r["answer"], "generate_ms": 0.0, "replayed": True}
            return
        words = r["answer"].split(" ")
        total = r["generate_ms"]
        for i in range(1, len(words)):
            time.sleep(REPLAY_WORD_S)
            if i % 2 == 0:
                yield {"stage": "token", "text": " ".join(words[:i]), "generate_ms": total * i / len(words),
                       "replayed": True}
        yield {"stage": "done", "answer": r["answer"], "generate_ms": total, "replayed": True}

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

    # explorer: recorded by app/snapshot.py for a few questions at a few λ values
    def explorer_questions(self) -> list[str]:
        return list(self.expl)

    def adaptive_defaults(self) -> dict:
        first = next(iter(self.expl.values()), {})
        lams = sorted({float(r["lam"]) for c in self.expl.values() for r in c.get("runs", [])}, reverse=True)
        return {"lams": lams, "lam95": first.get("lam95", lams[len(lams) // 2] if lams else 5e-5),
                "plain_nprobe": first.get("plain_nprobe", 32)}

    def map_background(self) -> dict | None:
        if not self.map_json:
            return None
        from app import semantic_map as M
        return M.layout_payload(M.layout_from_json(self.map_json))

    def explain(self, question: str, lam: float | None = None, k: int = 10, show: int = 5) -> dict:
        c = self.expl.get(question)
        if not c or not c.get("runs"):
            raise KeyError("Offline mode: pick one of the recorded questions.")
        lam = c.get("lam95") if lam is None else lam
        return min(c["runs"], key=lambda r: abs(np.log(r["lam"] / lam)))

    # your documents: needs the GPU (indexing and exact search run live)
    def library_info(self) -> dict | None:
        return None

    def kb_upload(self, path: str):
        raise KeyError("Uploading documents needs the live GPU dashboard.")

    def kb_ask(self, which: str, question: str, k: int = 5, generate: bool = True) -> dict:
        raise KeyError("Your documents need the live GPU dashboard.")

    # many users: the saved router sweep (no live batch, no presenter question)
    def router(self):
        if getattr(self, "_router", None) is None:
            self._router = load_router()
        return self._router

    def remeasure_router(self) -> dict:
        raise KeyError("Re-measuring needs the live GPU dashboard.")

    def crowd(self, n_users: int, mode: str = "auto", question: str | None = None, generate: bool = False,
              k: int = 10, show: int = 5) -> dict:
        """Offline: the router's decision and the saved measurements for this batch size (interpolated)."""
        r = self.router()
        if r is None:
            raise KeyError("No saved router measurements (results/rag/router_sweep.csv).")
        n = max(1, int(n_users))
        choice = r.choose(n)
        res = {e: {"batch_ms": v["batch_ms"], "qps": v["qps"], "recall10": v["recall10"]}
               for e, v in choice["estimates"].items()}
        return {"n": n, "mode": mode, "used": choice["engine"] if mode == "auto" else mode,
                "router": choice["engine"], "reason": choice["reason"], "estimates": choice["estimates"],
                "crossover": r.crossover(), "own_question": False, "results": res, "params": dict(r.param),
                "replayed": True}
