"""Phase 0 checks that need the GPU (run on Kaggle)."""
import numpy as np
import pytest

from baselines.common import to_numpy
from bench import datasets
from bench.ground_truth import exact_knn, recall_at_k
from conftest import requires_cupy, requires_torch_cuda


@pytest.fixture(scope="module")
def small():
    return datasets.synthetic(20_000, dim=128, nq=64, n_clusters=64, seed=3)


@requires_cupy
def test_cuda_smoke():
    from engine.cuda_loader import smoke_test
    assert smoke_test(verbose=False)


@requires_torch_cuda
def test_torch_bruteforce(small):
    from baselines.torch_bf import TorchBruteForce
    s = TorchBruteForce(mem_budget_gb=0.01)  # force several distance blocks
    s.build(small.xb)
    D, I = s.search(small.xq, 10)
    assert recall_at_k(to_numpy(I), small.gt, 10) >= 0.999
    D_ref, _ = exact_knn(small.xb, small.xq, 10)
    assert np.allclose(to_numpy(D), D_ref, rtol=1e-3, atol=1e-1)


def _faiss_gpu_ok():
    from baselines.faiss_bf import faiss_status
    return faiss_status()["gpus"] > 0


@requires_torch_cuda
def test_faiss_flat_gpu(small):
    if not _faiss_gpu_ok():
        pytest.skip("faiss without GPU support")
    from baselines.common import to_device
    from baselines.faiss_bf import FaissFlat
    s = FaissFlat(gpu=True)
    s.build(small.xb)
    _, I = s.search(to_device(small.xq), 10)
    assert recall_at_k(to_numpy(I), small.gt, 10) >= 0.999


@requires_torch_cuda
def test_faiss_ivf_gpu_full_probe(small):
    if not _faiss_gpu_ok():
        pytest.skip("faiss without GPU support")
    from baselines.faiss_bf import FaissIVF
    s = FaissIVF(nlist=32, nprobe=32, gpu=True, train_size=10_000)
    s.build(small.xb)
    _, I = s.search(small.xq, 10)
    assert recall_at_k(to_numpy(I), small.gt, 10) >= 0.999  # probing every list = exact
    assert s.list_sizes().sum() == small.xb.shape[0]
