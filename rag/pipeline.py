"""End-to-end RAG: question -> embedding -> vector search -> passages -> LLM answer.

    python -m rag.pipeline "Who invented the telephone?"
    python -m rag.pipeline "Who invented the telephone?" --engine faiss-flat-gpu --no-llm

Engines: WarpRAG fused CUDA brute force (Phase 2, the default), WarpRAG two-step
(Phase 1), PyTorch brute
force (the Phase 0 starting point) and FAISS. Later phases register more
WarpRAG engines in ENGINE_FACTORIES; nothing else changes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.common import to_device, to_numpy  # noqa: E402
from bench.timer import synchronize  # noqa: E402
from rag.build_corpus import load_passages  # noqa: E402
from rag.embed import embed_query, embeddings_path  # noqa: E402


def _warprag_ivf():
    from engine.ivf import CudaIVF
    return CudaIVF(nlist=256, nprobe=16)  # ~390 passages per list for the 100k-passage corpus


def _warprag_ivf_chunked():
    from engine.ivf import CudaIVF
    return CudaIVF(nlist=256, nprobe=16, mode="chunked", chunk=128)


def _warprag_ivf_adaptive():
    """Contribution C: query-adaptive IVF with the policy learned on this corpus (SQuAD questions).
    Trained and benchmarked by: python -m bench.run_bench --dataset rag --nlist 256 --chunk 128
    --sections adaptive (writes results/rag/adaptive_model.json)."""
    import json
    from bench import paths
    from engine.adaptive import AdaptiveIVF, Gain
    from engine.ivf import CudaIVF
    path = paths.results_dir("rag") / "adaptive_model.json"
    if not path.is_file():
        raise RuntimeError(f"{path} missing: run the adaptive benchmark on the rag dataset first")
    model = json.loads(path.read_text())
    base = CudaIVF(nlist=model["nlist"], mode="chunked", chunk=128)
    return AdaptiveIVF(base, Gain(model, model.get("lam_recall95", 5e-5)), p1=model["p1"])


def _warprag_fused():
    from engine.fused import CudaFusedBruteForce
    return CudaFusedBruteForce()


def _warprag_twostep():
    from engine.brute import CudaBruteForce
    return CudaBruteForce("tiled")


def _torch_bf():
    from baselines.torch_bf import TorchBruteForce
    return TorchBruteForce()


def _faiss_flat():
    from baselines.faiss_bf import FaissFlat
    return FaissFlat(gpu=True)


# name -> zero-argument factory returning an unbuilt searcher
ENGINE_FACTORIES = {
    "warprag-fused": _warprag_fused,
    "warprag-ivf": _warprag_ivf,
    "warprag-ivf-chunked": _warprag_ivf_chunked,
    "warprag-ivf-adaptive": _warprag_ivf_adaptive,
    "warprag-twostep": _warprag_twostep,
    "torch-flat-gpu": _torch_bf,
    "faiss-flat-gpu": _faiss_flat,
}
DEFAULT_ENGINE = "warprag-fused"


class RAGPipeline:
    def __init__(self, use_llm: bool = True, llm_name: str | None = None, llm: str = "auto",
                 llm_backup: bool = False):
        self.passages = load_passages()
        self.emb = np.load(embeddings_path())
        if len(self.passages) != self.emb.shape[0]:
            raise ValueError("passages.jsonl and embeddings.npy are out of sync; re-run rag.embed")
        self.engines: dict = {}
        self.engine_errors: dict = {}
        self.generator = None
        if use_llm:  # "auto": Gemini through the API when a key is set, else the local model
            from rag.generate import make_generator
            self.generator = make_generator(llm, llm_name, backup=llm_backup)

    def engine(self, name: str):
        if name not in self.engines:
            s = ENGINE_FACTORIES[name]()
            s.build(self.emb)
            self.engines[name] = s
        return self.engines[name]

    def available_engines(self) -> list[str]:
        names = []
        for name in ENGINE_FACTORIES:
            try:
                self.engine(name)
                names.append(name)
            except Exception as e:  # e.g. faiss-gpu missing
                self.engine_errors[name] = str(e)
        return names

    def retrieve(self, question: str, engine: str = DEFAULT_ENGINE, k: int = 5,
                 nprobe: int | None = None) -> dict:
        t0 = time.perf_counter()
        q = embed_query(question)
        t1 = time.perf_counter()
        searcher = self.engine(engine)
        if nprobe and hasattr(searcher, "set_nprobe"):  # IVF engines only
            searcher.set_nprobe(nprobe)
        qd = to_device(q) if searcher.device == "cuda" else q
        synchronize()
        t2 = time.perf_counter()
        D, I = searcher.search(qd, k)
        synchronize()
        t3 = time.perf_counter()
        ids, dists = to_numpy(I)[0], to_numpy(D)[0]
        hits = [{**self.passages[int(i)], "distance": float(d)} for i, d in zip(ids, dists) if i >= 0]
        return {"passages": hits, "embed_ms": (t1 - t0) * 1e3, "search_ms": (t3 - t2) * 1e3}

    def ask(self, question: str, engine: str = DEFAULT_ENGINE, k: int = 5,
            nprobe: int | None = None) -> dict:
        r = self.retrieve(question, engine, k, nprobe)
        if self.generator is not None:
            r["answer"], r["generate_ms"] = self.generator.answer(question, r["passages"])
        else:
            r["answer"], r["generate_ms"] = "(LLM disabled)", 0.0
        r["total_ms"] = r["embed_ms"] + r["search_ms"] + r["generate_ms"]
        return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--engine", default=DEFAULT_ENGINE, choices=sorted(ENGINE_FACTORIES))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--nprobe", type=int, default=None, help="lists to probe (IVF engines)")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--llm", default="auto", choices=("auto", "gemini", "qwen"),
                    help="answer writer: Gemini API (needs GEMINI_API_KEY), local Qwen, or auto")
    a = ap.parse_args()
    rag = RAGPipeline(use_llm=not a.no_llm, llm=a.llm)
    rag.retrieve(a.question, a.engine, a.k, a.nprobe)  # warm-up (builds index, loads models)
    r = rag.ask(a.question, a.engine, a.k, a.nprobe)
    for i, p in enumerate(r["passages"], 1):
        print(f"[{i}] ({p['distance']:.3f}) {p['title']}: {p['text'][:160]}...")
    print(f"\nAnswer: {r['answer']}")
    print(f"\nembed {r['embed_ms']:.1f} ms | search {r['search_ms']:.2f} ms | "
          f"generate {r['generate_ms']:.0f} ms | total {r['total_ms']:.0f} ms")


if __name__ == "__main__":
    main()
