"""Phase 4: chunked (load-balanced) IVF scan and the SM-timeline instrumentation (GPU only)."""
import numpy as np
import pytest

from bench import datasets
from bench.ground_truth import recall_at_k
from conftest import requires_cupy

pytestmark = requires_cupy


@pytest.fixture(scope="module")
def ivf():
    from engine.ivf import CudaIVF

    ds = datasets.synthetic(40_000, dim=64, nq=200, n_clusters=64, seed=11)
    index = CudaIVF(nlist=32, niter=10)
    index.build(ds.xb)
    return ds, index


@pytest.mark.parametrize("chunk", [7, 32, 100, 512, 10**6])
def test_work_items_cover_probed_lists(ivf, chunk):
    import cupy as cp
    from engine import ops

    ds, index = ivf
    probes = index.probe(cp.asarray(ds.xq[:13]), 5)
    it = ops.make_work_items(probes, index.list_off, chunk)
    n = it["n_items"]
    q, b, e = (cp.asnumpy(it[k])[:n] for k in ("item_q", "item_b", "item_e"))
    qoff = cp.asnumpy(it["query_off"])
    off = cp.asnumpy(index.list_off)
    P = cp.asnumpy(probes)
    assert qoff[0] == 0 and qoff[-1] == n and (np.diff(qoff) >= 0).all()
    assert ((e - b) > 0).all() and ((e - b) <= chunk).all()
    for qi in range(13):
        mine = slice(qoff[qi], qoff[qi + 1])
        assert (q[mine] == qi).all()
        covered = sorted(zip(b[mine], e[mine]))
        expected = []
        for lst in P[qi]:
            for s in range(off[lst], off[lst + 1], chunk):
                expected.append((s, min(off[lst + 1], s + chunk)))
        assert covered == sorted(expected)  # exactly the probed lists, no gaps, no overlaps


@pytest.mark.parametrize("chunk", [32, 128, 512, 10**6])
@pytest.mark.parametrize("batch", [1, 5, 200])
def test_chunked_equals_naive(ivf, chunk, batch):
    from baselines.common import to_numpy

    ds, index = ivf
    chunked = index.with_mode("chunked", chunk)
    for nprobe in (1, 8, 32):
        for k in (1, 10, 50):
            Dn, In = index.search(ds.xq[:batch], k, nprobe=nprobe)
            Dc, Ic = chunked.search(ds.xq[:batch], k, nprobe=nprobe)
            assert np.allclose(to_numpy(Dn), to_numpy(Dc), rtol=1e-5, atol=1e-4)
    D, I = chunked.search(ds.xq, 10, nprobe=32)  # full probe: exact
    assert recall_at_k(to_numpy(I), ds.gt, 10) >= 0.999


@pytest.mark.parametrize("mode", ["naive", "chunked"])
def test_timeline_records(ivf, mode):
    from baselines.common import to_numpy
    from engine import ops
    from instrument.timeline import summary, to_frame

    ds, index = ivf
    eng = index.with_mode(mode, 128)
    D0, _ = eng.search(ds.xq[:20], 10, nprobe=8)
    D1, _ = eng.search(ds.xq[:20], 10, nprobe=8, instrument=True, profile=True)
    assert np.allclose(to_numpy(D0), to_numpy(D1))  # instrumentation must not change results
    tl = eng.last_timeline
    assert tl.shape == (eng.last_profile["blocks"], 4)
    assert (tl[:, 2] >= tl[:, 1]).all() and (tl[:, 1] > 0).all()
    assert (tl[:, 0] < ops.sm_count()).all()
    probes = to_numpy(index.probe(ops.as_f32(ds.xq[:20]), 8))
    assert tl[:, 3].sum() == index.list_sizes[probes].sum()  # every probed vector scanned once
    s = summary(to_frame(tl), ops.sm_count())
    assert s["blocks"] == len(tl) and 0 < s["sm_busy_frac"] <= 1.0


def test_chunked_queue_stays_in_registers():
    from engine import ops

    for r in ops.topk_resources():
        if r["kernel"].startswith("ivf_scan_chunked") and r["K"] <= 32 and "local_size_bytes" in r:
            assert r["local_size_bytes"] == 0, f"{r['kernel']} spills to local memory"
