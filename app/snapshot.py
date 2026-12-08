"""Record everything the offline dashboard replays (run once on a GPU, ~5-10 minutes).

    python -m app.snapshot            # needs the RAG corpus + embeddings (rag.build_corpus, rag.embed)
    python -m app.snapshot --no-llm   # skip answers (faster, smaller)

Writes results/demo/:
    questions.json       every candidate question with its recall at each nprobe; "validated"
                         ones are where a small nprobe visibly changes the passages and nprobe 16
                         recovers the exact result (used by the Speed vs accuracy tab)
    quality_cache.json   passages, recall, search time and answer for validated questions x nprobe
    chat_cache.json      answers, passages and per-engine search times for the demo questions
    race.json            both benchmark races on the corpus
    recall_curve.csv     recall@10 and single-query time vs nprobe over 512 queries
    timeline_live_*.csv  SM timelines of the scan on the corpus (balanced and skewed index)
    list_sizes_live_*.csv
    pipeline.json        one end-to-end timing (embed / search / generate) for the Overview tab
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
CHAT_QUESTIONS = 8    # chat cache: the first validated questions, then the first candidates
MAX_VALIDATED = 5
K = 5


def _jsonable(r: dict) -> dict:
    return {k: (float(v) if hasattr(v, "item") else v) for k, v in r.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()

    from app.live import NPROBES, LiveLab

    out = paths.results_dir("demo")
    lab = LiveLab(use_llm=not a.no_llm)
    gen = not a.no_llm
    print(f"corpus: {lab.n:,} passages, {lab.dim}-d; engines: {lab.engines()}", flush=True)

    # warm-up: compile kernels, load models
    lab.ask(CANDIDATES[0], lab.engines()[0], K, generate=gen)
    lab.quality(CANDIDATES[0], 16, K, generate=False)

    # 1. validate questions: recall@5 of IVF vs exact at each nprobe (retrieval only)
    profiles = []
    for q in CANDIDATES:
        rec = {p: lab.quality(q, p, K, generate=False)["recall"] for p in NPROBES}
        validated = rec[1] <= 0.6 and rec[16] >= 1.0
        profiles.append({"question": q, "recall_by_nprobe": {str(p): r for p, r in rec.items()},
                         "validated": validated})
        print(f"  {'✓' if validated else ' '} {q:<52} " + " ".join(f"{p}:{r:.1f}" for p, r in rec.items()), flush=True)
    good = sorted([p for p in profiles if p["validated"]], key=lambda p: p["recall_by_nprobe"]["1"])
    if len(good) < 2:  # fall back to the questions most affected by nprobe, still marked unvalidated
        good = sorted(profiles, key=lambda p: (p["recall_by_nprobe"]["1"], -p["recall_by_nprobe"]["16"]))[:3]
    chosen = [p["question"] for p in good[:MAX_VALIDATED]]
    meta = {"created": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "gpu": lab.label().split(" · ")[0],
            "n_passages": lab.n, "dim": lab.dim, "k": K, "nprobes": list(NPROBES),
            "rule": "validated = recall@5 <= 0.6 at nprobe 1 and = 1.0 at nprobe 16 (IVF vs exact)",
            "questions": profiles}
    (out / "questions.json").write_text(json.dumps(meta, indent=1))

    # 2. quality cache for the chosen questions
    qual = {}
    for q in chosen:
        by = {}
        exact = None
        for p in NPROBES:
            r = lab.quality(q, p, K, generate=gen)
            exact = r["exact"]
            by[str(p)] = {k: r[k] for k in ("ivf", "search_ms", "recall", "answer", "generate_ms")}
        qual[q] = {"exact": exact, "by_nprobe": by}
        print(f"  quality cached: {q}", flush=True)
    (out / "quality_cache.json").write_text(json.dumps(qual, indent=1))

    # 3. chat cache
    chat_qs = (chosen + [c for c in CANDIDATES if c not in chosen])[:CHAT_QUESTIONS]
    chat = {}
    for q in chat_qs:
        main_r = lab.ask(q, "warprag-fused", K, generate=gen)
        engines = {}
        for e in lab.engines():
            r = lab.ask(q, e, K, generate=False)
            engines[e] = {"passages": r["passages"], "search_ms": r["search_ms"]}
        chat[q] = {"answer": main_r["answer"], "generate_ms": main_r["generate_ms"], "embed_ms": main_r["embed_ms"],
                   "engines": engines, "compare": lab.compare(q, K)}
        print(f"  chat cached: {q}", flush=True)
    (out / "chat_cache.json").write_text(json.dumps(chat, indent=1))
    r0 = lab.ask(chat_qs[0], "warprag-fused", K, generate=gen)
    (out / "pipeline.json").write_text(json.dumps({
        "question": chat_qs[0], "engine": "warprag-fused", "n_passages": lab.n,
        "embed_ms": r0["embed_ms"], "search_ms": r0["search_ms"], "generate_ms": r0["generate_ms"]}, indent=1))

    # 4. races
    race = {"note": f"{lab.n:,} passages × {lab.dim}-d, {lab.label().split(' · ')[0]}"}
    for kind in ("throughput", "latency"):
        rows = []
        for rows, status, _ in lab.race(kind):
            print(f"  [{kind}] {status}", flush=True)
        race[kind] = [_jsonable(r) for r in rows]
    (out / "race.json").write_text(json.dumps(race, indent=1))

    # 5. recall curve and SM timelines
    lab.recall_curve().to_csv(out / "recall_curve.csv", index=False)
    for clustering in ("kmeans", "skewed"):
        t = lab.timeline(clustering)
        t["naive"].to_csv(out / f"timeline_live_{clustering}_naive.csv", index=False)
        t["chunked"].to_csv(out / f"timeline_live_{clustering}_chunked.csv", index=False)
        pd.DataFrame({"list": range(len(t["sizes"])), "size": t["sizes"]}).to_csv(
            out / f"list_sizes_live_{clustering}.csv", index=False)
    print(f"wrote {sorted(p.name for p in out.iterdir())}")
    print(f"validated questions: {chosen}")


if __name__ == "__main__":
    main()
