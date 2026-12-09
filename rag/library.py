"""Knowledge base 2: your own documents (books, notes, a syllabus), searched exactly on the GPU.

    python -m rag.library build --name library /kaggle/input/my-books/*.pdf   # once, before the demo
    python -m rag.library info --name library

The Wikipedia corpus (knowledge base 1) keeps every engine, including adaptive IVF. This one is separate:
documents are split into ~150-word passages that remember their page, embedded with the same MiniLM model,
and searched with WarpRAG's fused exact kernel. At a few thousand passages exact search takes well under a
millisecond, faster than IVF's fixed costs, so IVF would only lose recall here (our scale results: IVF pays
off at millions of vectors). Adaptive IVF is not offered: its model is trained for the Wikipedia index.

Two uses:
    library   books indexed once with `build` (text extraction of 2,000 pages takes a while), loaded at start-up
    upload    a small document (PDF/TXT/MD) indexed live in the dashboard, within UPLOAD_LIMITS

Pure Python/NumPy except embedding (rag.embed) and the GPU engine (LiveLab), so it is tested without a GPU.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.build_corpus import rag_dir  # noqa: E402

WORDS, MIN_WORDS = 150, 30                     # same passage size as the Wikipedia corpus
TEXT_SUFFIXES = (".txt", ".md")
UPLOAD_LIMITS = {"bytes": 25 * 2**20, "chunks": 5_000, "pages": 600}
MIN_WORDS_PER_PAGE = 5                         # below this on average: no text layer (scanned PDF)


class ExtractionError(ValueError):
    """The document has no usable text (unsupported type, scanned PDF, empty file, over a limit)."""


# ------------------------------------------------------------------ text extraction (page by page)
def _clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def _pdf_pages(path: Path, max_pages: int | None) -> tuple[str, list[str]]:
    """(title, page texts). PyMuPDF if installed (fast), else pypdf."""
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        with fitz.open(str(path)) as doc:
            if max_pages and doc.page_count > max_pages:
                raise ExtractionError(f"{doc.page_count} pages; the live upload limit is {max_pages} "
                                      "(index big books once with `python -m rag.library build`)")
            title = (doc.metadata or {}).get("title") or ""
            return title, [page.get_text("text") for page in doc]
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ExtractionError("PDF support needs PyMuPDF or pypdf: pip install pymupdf") from e
    reader = PdfReader(str(path))
    if max_pages and len(reader.pages) > max_pages:
        raise ExtractionError(f"{len(reader.pages)} pages; the live upload limit is {max_pages}")
    title = (getattr(reader.metadata, "title", None) or "") if reader.metadata else ""
    return title, [(p.extract_text() or "") for p in reader.pages]


def extract_pages(path: str | Path, max_pages: int | None = None) -> tuple[str, list[tuple[int, str]]]:
    """(document title, [(page number from 1, cleaned text)]). Text files are one page per form feed."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        title, raw = _pdf_pages(path, max_pages)
    elif suffix in TEXT_SUFFIXES:
        title, raw = "", path.read_text(errors="replace").split("\f")
        if len(raw) > 1 and not raw[-1].strip():      # a final page break is not another page
            raw.pop()
    else:
        raise ExtractionError(f"unsupported file type {suffix or '(none)'}: use PDF, TXT or MD")
    pages = [(i + 1, _clean(t)) for i, t in enumerate(raw)]
    words = sum(len(t.split()) for _, t in pages)
    if words == 0:
        raise ExtractionError("no text found in the document")
    if suffix == ".pdf" and words / max(len(pages), 1) < MIN_WORDS_PER_PAGE:
        raise ExtractionError(f"only {words} words in {len(pages)} pages: this looks like a scanned PDF "
                              "without a text layer (OCR it first)")
    clean_title = title.strip() or path.stem.replace("_", " ").replace("-", " ").strip()
    return clean_title, pages


# ------------------------------------------------------------------ chunking (passages remember their pages)
def page_label(first: int, last: int) -> str:
    return f"p. {first}" if first == last else f"pp. {first}–{last}"


def chunk_pages(pages: list[tuple[int, str]], doc: str, words: int = WORDS, min_words: int = MIN_WORDS,
                start_id: int = 0) -> list[dict]:
    """~`words`-word passages across page breaks; each records its first and last page. A short tail is
    merged into the previous passage (or kept if it is the only one)."""
    stream = [(w, n) for n, text in pages for w in text.split()]
    out: list[dict] = []
    for s in range(0, len(stream), words):
        part = stream[s:s + words]
        if out and len(part) < min_words:            # merge the short tail
            prev = out[-1]
            prev["text"] += " " + " ".join(w for w, _ in part)
            prev["page_last"] = part[-1][1]
            continue
        out.append({"text": " ".join(w for w, _ in part), "page": part[0][1], "page_last": part[-1][1]})
    paged = len(pages) > 1                           # a plain text file without page breaks has no pages
    for i, p in enumerate(out):
        p.update(id=start_id + i, doc=doc, title=f"{doc}, {page_label(p['page'], p['page_last'])}" if paged else doc)
    return out


# ------------------------------------------------------------------ a knowledge base (passages + vectors)
@dataclass
class KnowledgeBase:
    name: str
    passages: list[dict]
    emb: np.ndarray                                     # (n, 384) float32, L2-normalised
    docs: list[dict] = field(default_factory=list)      # [{"title", "pages", "words", "file"}]
    timings: dict = field(default_factory=dict)         # extract_s, embed_s (build), load_s
    engine: object = None                               # GPU searcher, attached by LiveLab

    @property
    def n(self) -> int:
        return len(self.passages)

    def summary(self) -> dict:
        return {"name": self.name, "docs": len(self.docs), "pages": sum(d["pages"] for d in self.docs),
                "words": sum(d["words"] for d in self.docs), "passages": self.n, **self.timings}


def build_kb(name: str, files: list[str | Path], embed=None, limits: dict | None = None) -> KnowledgeBase:
    """Extract, chunk and embed `files`. `embed` maps texts -> (n, d) vectors (default rag.embed);
    `limits` (UPLOAD_LIMITS for live uploads) caps file size, pages and passages."""
    if embed is None:
        from rag.embed import embed_texts as embed
    passages, docs = [], []
    t0 = time.perf_counter()
    for f in files:
        f = Path(f)
        if limits and f.stat().st_size > limits["bytes"]:
            raise ExtractionError(f"{f.name} is {f.stat().st_size / 2**20:.0f} MB; the upload limit is "
                                  f"{limits['bytes'] / 2**20:.0f} MB")
        title, pages = extract_pages(f, limits["pages"] if limits else None)
        chunks = chunk_pages(pages, title, start_id=len(passages))
        passages += chunks
        docs.append({"title": title, "pages": len(pages), "words": sum(len(t.split()) for _, t in pages),
                     "file": f.name})
        if limits and len(passages) > limits["chunks"]:
            raise ExtractionError(f"{len(passages):,} passages; the upload limit is {limits['chunks']:,}")
    t1 = time.perf_counter()
    emb = np.ascontiguousarray(embed([p["text"] for p in passages]), dtype=np.float32)
    t2 = time.perf_counter()
    return KnowledgeBase(name, passages, emb, docs, {"extract_s": t1 - t0, "embed_s": t2 - t1})


def kb_dir(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("knowledge base names use letters, digits, - and _")
    return rag_dir() / "library" / name


def save_kb(kb: KnowledgeBase) -> Path:
    d = kb_dir(kb.name)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "embeddings.npy", kb.emb)
    with (d / "passages.jsonl").open("w") as f:
        for p in kb.passages:
            f.write(json.dumps(p) + "\n")
    (d / "meta.json").write_text(json.dumps({"name": kb.name, "docs": kb.docs, "timings": kb.timings}, indent=1))
    return d


def load_kb(name: str) -> KnowledgeBase | None:
    d = kb_dir(name)
    if not (d / "embeddings.npy").is_file():
        return None
    t0 = time.perf_counter()
    meta = json.loads((d / "meta.json").read_text())
    with (d / "passages.jsonl").open() as f:
        passages = [json.loads(line) for line in f]
    emb = np.load(d / "embeddings.npy")
    if len(passages) != emb.shape[0]:
        raise ValueError(f"{d}: passages.jsonl and embeddings.npy are out of sync; rebuild it")
    timings = {**meta.get("timings", {}), "load_s": time.perf_counter() - t0}
    return KnowledgeBase(name, passages, emb, meta.get("docs", []), timings)


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="index documents (PDF/TXT/MD) into a saved knowledge base")
    b.add_argument("files", nargs="+")
    b.add_argument("--name", default="library")
    i = sub.add_parser("info", help="show a saved knowledge base")
    i.add_argument("--name", default="library")
    a = ap.parse_args()
    if a.cmd == "build":
        kb = build_kb(a.name, sorted(a.files))
        d = save_kb(kb)
        s = kb.summary()
        print(f"{s['docs']} documents, {s['pages']:,} pages, {s['words']:,} words -> {s['passages']:,} passages "
              f"(extract {s['extract_s']:.1f} s, embed {s['embed_s']:.1f} s) saved to {d}")
        for doc in kb.docs:
            print(f"  {doc['title']}: {doc['pages']:,} pages ({doc['file']})")
    else:
        kb = load_kb(a.name)
        print("not built" if kb is None else json.dumps(kb.summary(), indent=1))


if __name__ == "__main__":
    main()
