"""Phase 5: CUDA Graph capture and replay give the same results as normal search (GPU only)."""
import numpy as np
import pytest

from bench import datasets
from conftest import requires_cupy

pytestmark = requires_cupy


@pytest.fixture(scope="module")
def data():
    return datasets.synthetic(30_000, dim=64, nq=20, n_clusters=32, seed=21, with_gt=False)


def _engines(ds):
    from engine.fused import CudaFusedBruteForce
    from engine.ivf import CudaIVF

    fused = CudaFusedBruteForce()
    fused.build(ds.xb)
    ivf = CudaIVF(nlist=32, nprobe=8, niter=5)
    ivf.build(ds.xb)
    return {"fused": fused, "ivf-naive": ivf}


@pytest.mark.parametrize("batch", [1, 4])
def test_replay_matches_search(data, batch):
    import cupy as cp
    from engine.graphs import GraphedSearch

    for name, eng in _engines(data).items():
        g = GraphedSearch(eng, k=10, batch=batch)
        for s in range(0, 12, batch):  # several different query sets through one graph
            q = data.xq[s:s + batch]
            D_ref, I_ref = eng.search(q, 10)
            g.set_queries(q)
            D, I = g.replay()
            g.stream.synchronize()
            assert np.allclose(cp.asnumpy(D), cp.asnumpy(D_ref), rtol=1e-5, atol=1e-4), name
            assert np.array_equal(cp.asnumpy(I), cp.asnumpy(I_ref)) or \
                np.allclose(cp.asnumpy(D), cp.asnumpy(D_ref)), name


def test_chunked_ivf_cannot_be_captured(data):
    """The chunked scan reads its work-item count on the host: capture must fail loudly."""
    from engine.graphs import GraphedSearch
    from engine.ivf import CudaIVF

    ivf = CudaIVF(nlist=32, nprobe=8, niter=5, mode="chunked", chunk=128)
    ivf.build(data.xb)
    with pytest.raises(Exception):
        GraphedSearch(ivf, k=10, batch=1)
    D, I = ivf.search(data.xq[:2], 10)  # the engine still works normally afterwards
    assert D.shape == (2, 10)
