"""Embed passages and questions with all-MiniLM-L6-v2 (384-d, L2-normalised).

    python -m rag.embed            # writes <data_dir>/rag/embeddings.npy

Because the vectors are normalised, ranking by squared L2 distance is the same as
ranking by cosine similarity, so every engine searches with plain L2.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.build_corpus import load_passages, rag_dir  # noqa: E402

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model(device: str | None = None):
    from sentence_transformers import SentenceTransformer
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(MODEL_NAME, device=device)


def embed_texts(texts: list[str], batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
    emb = get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=show_progress)
    return np.ascontiguousarray(emb, dtype=np.float32)


def embed_query(question: str) -> np.ndarray:
    """(1, 384) float32."""
    return embed_texts([question])


def embeddings_path() -> Path:
    return rag_dir() / "embeddings.npy"


def main() -> None:
    passages = load_passages()
    texts = [f"{p['title']}. {p['text']}" for p in passages]
    emb = embed_texts(texts, show_progress=True)
    np.save(embeddings_path(), emb)
    print(f"wrote {emb.shape} embeddings to {embeddings_path()}")


if __name__ == "__main__":
    main()
