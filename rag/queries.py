"""Real questions for the RAG corpus: SQuAD v1.1, embedded with the same MiniLM model.

    python -m rag.queries                 # needs rag.build_corpus + rag.embed first; GPU recommended

Writes to <data_dir>/rag/:
    queries.npy       (n, 384) float32, L2-normalised question embeddings
    queries_gt.npy    (n, 64) int32 exact nearest passages (squared L2 = cosine ranking)
    queries.jsonl     one {"question", "split", "answers", "title"} per row

Row order: the first --test questions come from SQuAD's validation split (the benchmark uses the
first --max-queries queries for testing); the rest come from the train split (used only to train
the adaptive search policy). Questions are de-duplicated; sampling is seeded.
The questions are about English Wikipedia; our corpus is Simple English Wikipedia, so many have a
close passage but not all. For vector-search recall that does not matter: the ground truth is the
exact nearest-neighbour search over the same corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.build_corpus import rag_dir  # noqa: E402
from rag.embed import embed_texts, embeddings_path  # noqa: E402

GT_K = 64


def queries_paths() -> dict:
    d = rag_dir()
    return {"emb": d / "queries.npy", "gt": d / "queries_gt.npy", "meta": d / "queries.jsonl"}


def _squad():
    from datasets import load_dataset
    for name in ("rajpurkar/squad", "squad"):
        try:
            return load_dataset(name)
        except Exception as e:  # older hub names / offline mirrors
            err = e
    raise RuntimeError(f"could not load SQuAD from the Hugging Face hub: {err}")


def _sample(split, n: int, seed: int) -> list[dict]:
    seen, rows = set(), []
    order = np.random.default_rng(seed).permutation(len(split))
    for i in order:
        r = split[int(i)]
        q = r["question"].strip()
        if q.lower() in seen or len(q) < 8:
            continue
        seen.add(q.lower())
        rows.append({"question": q, "title": r["title"], "answers": r["answers"]["text"][:3]})
        if len(rows) == n:
            break
    return rows


def exact_gt(corpus: np.ndarray, queries: np.ndarray, k: int = GT_K) -> np.ndarray:
    try:
        from engine.fused import CudaFusedBruteForce
        from baselines.common import to_numpy
        s = CudaFusedBruteForce()
        s.build(corpus)
        out = [to_numpy(s.search(queries[i:i + 1024], k)[1]) for i in range(0, len(queries), 1024)]
        return np.concatenate(out).astype(np.int32)
    except ImportError:  # no CuPy: exact search on the CPU (slow for 100k x 10k)
        from bench.ground_truth import exact_knn
        return exact_knn(corpus, queries, k)[1].astype(np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=4096, help="questions from the validation split (test set)")
    ap.add_argument("--train", type=int, default=6000, help="questions from the train split (policy training)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    corpus = np.load(embeddings_path())
    sq = _squad()
    rows = ([{**r, "split": "validation"} for r in _sample(sq["validation"], a.test, a.seed)]
            + [{**r, "split": "train"} for r in _sample(sq["train"], a.train, a.seed + 1)])
    emb = embed_texts([r["question"] for r in rows], show_progress=True)
    gt = exact_gt(corpus, emb)
    p = queries_paths()
    np.save(p["emb"], emb)
    np.save(p["gt"], gt)
    with p["meta"].open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_val = sum(r["split"] == "validation" for r in rows)
    print(f"wrote {len(rows)} questions ({n_val} validation = test, {len(rows) - n_val} train) "
          f"and exact top-{gt.shape[1]} passages to {p['emb'].parent}")


if __name__ == "__main__":
    main()
