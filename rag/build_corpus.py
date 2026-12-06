"""Build the demo corpus: Simple English Wikipedia split into ~150-word passages.

    python -m rag.build_corpus --max-passages 100000

Writes <data_dir>/rag/passages.jsonl with one {"id", "title", "text"} per line.
Needs Internet on Kaggle (downloads the Hugging Face dataset once).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import paths  # noqa: E402

HF_DATASET = ("wikimedia/wikipedia", "20231101.simple")


def rag_dir() -> Path:
    d = paths.data_dir() / "rag"
    d.mkdir(parents=True, exist_ok=True)
    return d


def split_passages(text: str, words: int = 150, min_words: int = 30):
    """Split an article into passages of about `words` words, keeping paragraphs together."""
    chunk: list[str] = []
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        chunk.extend(para.split())
        while len(chunk) >= words:
            yield " ".join(chunk[:words])
            chunk = chunk[words:]
    if len(chunk) >= min_words:
        yield " ".join(chunk)


def build(max_passages: int = 100_000, words: int = 150) -> Path:
    from datasets import load_dataset

    ds = load_dataset(*HF_DATASET, split="train", streaming=True)
    out = rag_dir() / "passages.jsonl"
    n = 0
    with out.open("w") as f:
        for art in ds:
            for p in split_passages(art["text"], words):
                f.write(json.dumps({"id": n, "title": art["title"], "text": p}) + "\n")
                n += 1
                if n >= max_passages:
                    print(f"wrote {n} passages to {out}")
                    return out
    print(f"wrote {n} passages to {out}")
    return out


def load_passages(path: Path | None = None) -> list[dict]:
    path = path or rag_dir() / "passages.jsonl"
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-passages", type=int, default=100_000)
    ap.add_argument("--words", type=int, default=150)
    a = ap.parse_args()
    build(a.max_passages, a.words)
