"""Record what the offline dashboard replays (run once on a GPU, ~5 minutes).

    python -m app.snapshot            # needs the RAG corpus + embeddings (rag.build_corpus, rag.embed)
    python -m app.snapshot --no-llm   # skip answers (faster, smaller)

Writes results/demo/:
    questions.json       when and where the snapshot was recorded (GPU, corpus size)
    chat_cache.json      Ask WarpRAG: answer, and per engine the passages, search time and inspection
                         (exact-search marks, IVF group per passage) for the demo questions
    explain_cache.json   Try adaptive search: the explorer for a few questions at several λ values
    map_layout.json      the semantic map's background (IVF groups as islands) for those runs
    race.json            both benchmark races on the corpus
    timeline_live_*.csv  SM timelines of the scan on the corpus (balanced and skewed index)
    list_sizes_live_*.csv
The Many users tab replays results/rag/router_sweep.csv (bench.router_sweep); Your documents needs the GPU.
Download results/demo/ after the run and commit it: it is the presentation-day backup (--offline).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from bench import paths  # noqa: E402

# Broad, factual questions Simple English Wikipedia covers. Validation decides which ones
# show the nprobe trade-off; the recall curve over 512 random queries is always shown next
# to them, so the examples are never presented out of context.
CANDIDATES = [
    "What causes the seasons on Earth?",
    "Who invented the telephone?",
    "How does photosynthesis work?",
    "Why is the sky blue?",
    "What is the largest planet in the Solar System?",
    "Who painted the Mona Lisa?",
    "How do vaccines protect people from disease?",
    "What is the capital city of Australia?",
    "How does a volcano erupt?",
    "Who was the first person to walk on the Moon?",
    "What is DNA made of?",
    "How do bees make honey?",
    "What language is spoken in Brazil?",
    "Why did the Roman Empire fall?",
    "How does a rainbow form?",
    "What is the speed of light?",
    "Who wrote Romeo and Juliet?",
    "How do earthquakes happen?",
    "What is the tallest mountain in the world?",
    "How does the human heart pump blood?",
    "What is a black hole?",
    "Who discovered penicillin?",
    "What do pandas eat?",
    "How are glaciers formed?",
]
CHAT_QUESTIONS = 8      # Ask WarpRAG: the first demo questions
EXPLAIN_QUESTIONS = 6   # Try adaptive search: demo questions, then SQuAD test questions
EXPLAIN_LAMS = 5        # λ positions recorded per explorer question (plus the model's own λ)
K = 5


def _jsonable(r: dict) -> dict:
    return {k: (float(v) if hasattr(v, "item") else v) for k, v in r.items()}


def explain_lams(lams: list[float], lam95: float, n: int = EXPLAIN_LAMS) -> list[float]:
    """n λ values spread over the sweep (cheapest first), always including the model's λ for recall 0.95."""
    import numpy as np
    if not lams:
        return [lam95]
    idx = {int(round(i)) for i in np.linspace(0, len(lams) - 1, n)}
    idx.add(int(np.argmin([abs(np.log(l / lam95)) for l in lams])))
    return [lams[i] for i in sorted(idx)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()

    from app.live import LiveLab

    out = paths.results_dir("demo")
    lab = LiveLab(use_llm=not a.no_llm)
    gen = not a.no_llm
    print(f"corpus: {lab.n:,} passages, {lab.dim}-d; engines: {lab.engines()}", flush=True)
    lab.ask(CANDIDATES[0], lab.engines()[0], K, generate=gen)  # warm-up: compile kernels, load models

    meta = {"created": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "gpu": lab.label().split(" · ")[0],
            "n_passages": lab.n, "dim": lab.dim, "k": K, "questions": []}
    (out / "questions.json").write_text(json.dumps(meta, indent=1))

    # 1. Ask WarpRAG: one answer per question, every engine's passages + inspection
    chat = {}
    for q in CANDIDATES[:CHAT_QUESTIONS]:
        main_r = lab.ask(q, "warprag-fused", K, generate=gen)
        engines = {}
        for e in lab.engines():
            r = lab.ask(q, e, K, generate=False)
            engines[e] = {"passages": r["passages"], "search_ms": r["search_ms"], "inspect": r.get("inspect")}
        chat[q] = {"answer": main_r["answer"], "generate_ms": main_r["generate_ms"], "embed_ms": main_r["embed_ms"],
                   "engines": engines, "compare": lab.compare(q, K)}
        print(f"  chat cached: {q}", flush=True)
    (out / "chat_cache.json").write_text(json.dumps(chat, indent=1))

    # 2. Try adaptive search: the explorer at a few λ values
    d = lab.adaptive_defaults()
    lams = explain_lams(d["lams"], d["lam95"])
    expl = {}
    for q in lab.explorer_questions()[:EXPLAIN_QUESTIONS]:
        runs = [lab.explain(q, lam) for lam in lams]
        expl[q] = {"lam95": d["lam95"], "plain_nprobe": d["plain_nprobe"], "runs": runs}
        print(f"  explorer cached: {q} (budgets {[r['m_kernel'] for r in runs]})", flush=True)
    (out / "explain_cache.json").write_text(json.dumps(expl, indent=1))
    from app import semantic_map as M
    (out / "map_layout.json").write_text(json.dumps(M.layout_to_json(lab.map_layout(), [])))

    # 3. races
    race = {"note": f"{lab.n:,} passages × {lab.dim}-d, {lab.label().split(' · ')[0]}"}
    for kind in ("throughput", "latency"):
        rows = []
        for rows, status, _ in lab.race(kind):
            print(f"  [{kind}] {status}", flush=True)
        race[kind] = [_jsonable(r) for r in rows]
    (out / "race.json").write_text(json.dumps(race, indent=1))

    # 4. SM timelines
    for clustering in ("kmeans", "skewed"):
        t = lab.timeline(clustering)
        t["naive"].to_csv(out / f"timeline_live_{clustering}_naive.csv", index=False)
        t["chunked"].to_csv(out / f"timeline_live_{clustering}_chunked.csv", index=False)
        pd.DataFrame({"list": range(len(t["sizes"])), "size": t["sizes"]}).to_csv(
            out / f"list_sizes_live_{clustering}.csv", index=False)
    print(f"wrote {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()
