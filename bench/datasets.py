"""Datasets: SIFT1M (main), GloVe-100 (optional), synthetic clustered data.

    python -m bench.datasets sift1m      # download/convert once, cache as .npy

SIFT1M is looked up in this order:
  1. cached .npy files in <data_dir>/sift1m/
  2. sift_base.fvecs / sift_query.fvecs / sift_groundtruth.ivecs anywhere in the
     data dir or an attached Kaggle dataset (the quickest option on Kaggle)
  3. download of the original tarball (needs Internet turned on in Kaggle)
"""
from __future__ import annotations

import os
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench import paths

SIFT_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
# exact sizes, so a truncated download / restored copy is detected and fetched again
SIFT_BYTES = {"sift.tar.gz": 168_280_445, "sift_base.fvecs": 516_000_000,
              "sift_query.fvecs": 5_160_000, "sift_groundtruth.ivecs": 4_040_000}
SIFT_SHAPES = {"base.npy": (1_000_000, 128), "query.npy": (10_000, 128), "gt.npy": (10_000, 100)}
GLOVE_URL = "http://ann-benchmarks.com/glove-100-angular.hdf5"


@dataclass
class Dataset:
    name: str
    xb: np.ndarray  # (N, d) float32 database
    xq: np.ndarray  # (nq, d) float32 queries
    gt: np.ndarray  # (nq, >=10) int32 exact nearest-neighbour ids
    metric: str = "l2"

    @property
    def dim(self) -> int:
        return self.xb.shape[1]

    def __repr__(self) -> str:
        return (f"Dataset({self.name}: base {self.xb.shape}, queries {self.xq.shape}, "
                f"gt {self.gt.shape}, metric={self.metric})")


# ---------------------------------------------------------------- .fvecs / .ivecs
def _read_vecs(path: Path, dtype) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.zeros((0, 0), dtype=dtype)
    d = int(raw[0])
    rows = raw.reshape(-1, d + 1)
    if not (rows[:, 0] == d).all():
        raise ValueError(f"{path}: inconsistent vector dimensions")
    return np.ascontiguousarray(rows[:, 1:]).view(dtype)


def read_fvecs(path) -> np.ndarray:
    return _read_vecs(Path(path), np.float32)


def read_ivecs(path) -> np.ndarray:
    return _read_vecs(Path(path), np.int32)


def _write_vecs(path, x: np.ndarray, dtype) -> None:
    x = np.ascontiguousarray(x, dtype=dtype)
    n, d = x.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = x.view(np.int32)
    out.tofile(path)


def write_fvecs(path, x) -> None:
    _write_vecs(path, x, np.float32)


def write_ivecs(path, x) -> None:
    _write_vecs(path, x, np.int32)


# ---------------------------------------------------------------- SIFT1M
def _size_ok(p: Path | None) -> bool:
    return p is not None and p.is_file() and (p.name not in SIFT_BYTES or p.stat().st_size == SIFT_BYTES[p.name])


def _npy_ok(p: Path) -> bool:
    try:
        shape = np.load(p, mmap_mode="r").shape  # reads the header only; fails if the file is short
    except (ValueError, OSError):
        return False
    return SIFT_SHAPES.get(p.name, shape) == shape


def _download(url: str, dest: Path) -> Path:
    if _size_ok(dest):
        return dest
    print(f"Downloading {url} -> {dest} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def _extract_sift(tar_path: Path, out_dir: Path) -> None:
    wanted = {"sift_base.fvecs", "sift_query.fvecs", "sift_groundtruth.ivecs"}
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in wanted and member.isfile():
                src = tar.extractfile(member)
                (out_dir / name).write_bytes(src.read())


def _save_atomic(path: Path, a: np.ndarray) -> None:
    """Write to a temporary file, then rename: a reader never sees a half-written cache file
    (an interrupted conversion used to leave a truncated base.npy that later loads tripped over)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)


def load_sift1m() -> Dataset:
    cache = paths.data_dir() / "sift1m"
    npys = [cache / f for f in ("base.npy", "query.npy", "gt.npy")]
    if all(p.is_file() for p in npys):
        if all(_npy_ok(p) for p in npys):
            xb, xq, gt = (np.load(p) for p in npys)
            return Dataset("sift1m", xb, xq, gt)
        print("SIFT1M .npy cache is incomplete (truncated copy?): rebuilding it", flush=True)

    names = ("sift_base.fvecs", "sift_query.fvecs", "sift_groundtruth.ivecs")
    found = [paths.find_file(n) for n in names]
    if not all(_size_ok(f) for f in found):
        raw_dir = paths.data_dir() / "sift_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        try:
            tar = _download(SIFT_URL, paths.data_dir() / "sift.tar.gz")
        except Exception as e:  # FTP is sometimes blocked
            raise RuntimeError(
                "Could not find or download SIFT1M. On Kaggle: turn Internet on, or attach a "
                "Kaggle dataset that contains sift_base.fvecs, sift_query.fvecs and "
                f"sift_groundtruth.ivecs. Download error: {e}") from e
        _extract_sift(tar, raw_dir)
        found = [raw_dir / n for n in names]

    print("Converting SIFT1M to .npy ...", flush=True)
    xb, xq, gt = read_fvecs(found[0]), read_fvecs(found[1]), read_ivecs(found[2])
    cache.mkdir(parents=True, exist_ok=True)
    for p, a in zip(npys, (xb, xq, gt)):
        _save_atomic(p, a)
    return Dataset("sift1m", xb, xq, gt)


# ---------------------------------------------------------------- GloVe-100
def load_glove100() -> Dataset:
    """GloVe-100 (angular). Vectors are L2-normalised, so L2 ranking equals cosine ranking."""
    cache = paths.data_dir() / "glove100"
    npys = [cache / f for f in ("base.npy", "query.npy", "gt.npy")]
    if all(p.is_file() for p in npys):
        xb, xq, gt = (np.load(p) for p in npys)
        return Dataset("glove100", xb, xq, gt)

    import h5py

    h5 = paths.find_file("glove-100-angular.hdf5") or _download(
        GLOVE_URL, paths.data_dir() / "glove-100-angular.hdf5")
    with h5py.File(h5, "r") as f:
        xb = np.asarray(f["train"], dtype=np.float32)
        xq = np.asarray(f["test"], dtype=np.float32)
        gt = np.asarray(f["neighbors"], dtype=np.int32)
    xb /= np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-12)
    xq /= np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1e-12)
    cache.mkdir(parents=True, exist_ok=True)
    for p, a in zip(npys, (xb, xq, gt)):
        _save_atomic(p, a)
    return Dataset("glove100", xb, xq, gt)


# ---------------------------------------------------------------- synthetic
def synthetic(n: int, dim: int = 128, nq: int = 1000, n_clusters: int = 256,
              seed: int = 0, with_gt: bool = True) -> Dataset:
    """Gaussian-mixture data with uneven cluster weights (some clusters much bigger)."""
    from bench.ground_truth import exact_knn

    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32) * 4
    weights = rng.pareto(1.5, n_clusters) + 0.1
    weights /= weights.sum()

    def sample(m):
        c = rng.choice(n_clusters, size=m, p=weights)
        return (centers[c] + rng.standard_normal((m, dim)).astype(np.float32)).astype(np.float32)

    xb, xq = sample(n), sample(nq)
    gt = exact_knn(xb, xq, 10)[1] if with_gt else np.zeros((nq, 0), dtype=np.int32)
    return Dataset(f"synthetic{n}", xb, xq, gt)


def load_rag() -> Dataset:
    """The RAG corpus (Simple English Wikipedia passages, MiniLM 384-d, L2-normalised) with SQuAD
    questions as queries. Needs rag.build_corpus, rag.embed and rag.queries first."""
    d = paths.data_dir() / "rag"
    files = [d / f for f in ("embeddings.npy", "queries.npy", "queries_gt.npy")]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise RuntimeError(f"missing {missing} in {d}: run python -m rag.build_corpus, python -m rag.embed "
                           f"and python -m rag.queries first")
    xb, xq, gt = (np.load(f) for f in files)
    return Dataset("rag", np.ascontiguousarray(xb, dtype=np.float32),
                   np.ascontiguousarray(xq, dtype=np.float32), gt.astype(np.int32))


def load(name: str) -> Dataset:
    name = name.lower()
    if name == "sift1m":
        return load_sift1m()
    if name in ("glove100", "glove-100"):
        return load_glove100()
    if name == "rag":
        return load_rag()
    if name.startswith("synthetic"):
        n = int(name.split(":")[1]) if ":" in name else 100_000
        return synthetic(n)
    raise ValueError(f"unknown dataset {name!r}")


if __name__ == "__main__":
    ds = load(sys.argv[1] if len(sys.argv) > 1 else "sift1m")
    print(ds)
