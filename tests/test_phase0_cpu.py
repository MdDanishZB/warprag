"""Phase 0 checks that need no GPU (run anywhere: python -m pytest tests -q)."""
import numpy as np
import pandas as pd
import pytest

from baselines.numpy_bf import NumpyBruteForce
from bench import datasets, paths
from bench.ground_truth import exact_knn, recall_at_k
from engine.cuda_loader import read_source
from rag.build_corpus import split_passages


def test_fvecs_ivecs_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 17)).astype(np.float32)
    ids = rng.integers(0, 1000, (50, 10)).astype(np.int32)
    datasets.write_fvecs(tmp_path / "a.fvecs", x)
    datasets.write_ivecs(tmp_path / "a.ivecs", ids)
    assert np.array_equal(datasets.read_fvecs(tmp_path / "a.fvecs"), x)
    assert np.array_equal(datasets.read_ivecs(tmp_path / "a.ivecs"), ids)


def test_recall_at_k():
    gt = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k(gt, gt, 3) == 1.0
    assert recall_at_k(np.array([[3, 2, 1], [6, 5, 4]]), gt, 3) == 1.0  # order does not matter
    assert recall_at_k(np.array([[1, 9, 9], [4, 5, 9]]), gt, 3) == pytest.approx(3 / 6)
    with pytest.raises(ValueError):
        recall_at_k(gt[:1], gt, 3)


def test_exact_knn_matches_full_sort():
    rng = np.random.default_rng(1)
    xb = rng.standard_normal((3000, 24)).astype(np.float32)
    xq = rng.standard_normal((40, 24)).astype(np.float32)
    D, I = exact_knn(xb, xq, 10, batch=7)
    full = ((xq[:, None, :].astype(np.float64) - xb[None, :, :]) ** 2).sum(-1)
    ref = np.argsort(full, axis=1)[:, :10]
    assert recall_at_k(I, ref, 10) == 1.0
    assert np.allclose(D, np.take_along_axis(full, ref, 1), rtol=1e-4, atol=1e-3)


def test_numpy_baseline_matches_exact():
    ds = datasets.synthetic(5000, dim=32, nq=50, n_clusters=16, seed=2)
    s = NumpyBruteForce(query_block=16)
    s.build(ds.xb)
    D, I = s.search(ds.xq, 10)
    assert recall_at_k(I, ds.gt, 10) >= 0.999
    D_ref, _ = exact_knn(ds.xb, ds.xq, 10)
    assert np.allclose(D, D_ref, rtol=1e-3, atol=1e-2)


def test_paths_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("WARPRAG_DATA", str(tmp_path / "d"))
    monkeypatch.setenv("WARPRAG_RESULTS", str(tmp_path / "r"))
    assert paths.data_dir() == tmp_path / "d"
    assert paths.results_dir("x") == tmp_path / "r" / "x"
    (tmp_path / "d" / "needle.txt").write_text("hi")
    assert paths.find_file("needle.txt") == tmp_path / "d" / "needle.txt"


def test_header_is_inlined():
    src = read_source("smoke.cu")
    directives = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("#")]
    assert not any(d.startswith("#include") or d.startswith("#pragma once") for d in directives)
    assert "wr_warp_sum" in src


def test_split_passages():
    text = "\n".join(["word " * 100, "", "more " * 120])
    ps = list(split_passages(text, words=150, min_words=30))
    assert [len(p.split()) for p in ps] == [150, 70]


def test_plots_from_csv(tmp_path):
    from bench.plots import make_all

    rows = []
    for method, device, base in [("torch-flat-gpu", "cuda", 900), ("numpy-flat-cpu", "cpu", 20)]:
        for b in (1, 16, 256):
            rows.append({"method": method, "device": device, "batch": b, "qps": base * b ** 0.5,
                         "recall10": 1.0, "nprobe": np.nan})
    for p in (1, 4, 16):
        rows.append({"method": "faiss-ivf-gpu", "device": "cuda", "batch": 256, "qps": 1e5 / p,
                     "recall10": 1 - 0.3 / p, "nprobe": p})
    pd.DataFrame(rows).to_csv(tmp_path / "baselines.csv", index=False)
    written = make_all(tmp_path)
    assert {p.name for p in written} == {"fig_qps_vs_batch.png", "fig_recall_qps.png"}


def test_run_bench_args():
    from bench.run_bench import parse_args

    a = parse_args(["--quick", "--batches", "1,16"])
    assert a.batches == [1, 16] and a.max_queries == 1024 and a.sections == ["baselines"]
