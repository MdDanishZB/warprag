"""WarpRAG benchmark runner.

    python -m bench.run_bench --dataset sift1m --sections baselines
    python -m bench.run_bench --dataset sift1m --sections baselines --quick

Phase 0 has one section, `baselines`: NumPy (CPU), PyTorch (GPU), FAISS Flat
and IVF-Flat (CPU and GPU). Later phases register more sections in SECTIONS.

Protocol (build plan, Phase 5):
  * throughput: the first `--max-queries` queries processed in batches of B;
    QPS = queries / total time; recall@10 from the same run's results
  * GPU searchers get device-resident queries, so host<->GPU transfer is not
    timed (the `includes_transfer` column says when it is)
  * warm-up runs first, then the median of `--repeat` runs
  * CPU baselines run on a small query subset (`--cpu-queries`) to keep run time sane
Results go to results/<dataset>/*.csv plus meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from baselines.common import free_gpu_memory, gpu_memory_used_mb, has_gpu, to_device, to_numpy  # noqa: E402
from bench import datasets, paths  # noqa: E402
from bench.ground_truth import recall_at_k  # noqa: E402
from bench.timer import synchronize, time_fn  # noqa: E402


# ---------------------------------------------------------------- shared protocol helpers
def run_batches(searcher, xq, k: int, batch: int) -> list:
    out = []
    for s in range(0, xq.shape[0], batch):
        _, I = searcher.search(xq[s:s + batch], k)
        out.append(I)
    return out


def measure_throughput(searcher, xq, gt, k: int, batch: int, repeat: int, warmup: int = 1) -> dict:
    nq = xq.shape[0]
    I = np.concatenate([to_numpy(i) for i in run_batches(searcher, xq, k, batch)])
    recall = recall_at_k(I, gt[:nq], k)
    st = time_fn(lambda: run_batches(searcher, xq, k, batch), searcher.device,
                 warmup=warmup, repeat=repeat)
    return {"batch": batch, "n_queries": nq, "total_ms": st.median_ms, "total_ms_std": st.std_ms,
            "qps": nq / (st.median_ms / 1e3), "recall10": recall}


def measure_latency(searcher, xq, k: int, batch: int, n_calls: int = 200, warmup: int = 10) -> dict:
    """Time `n_calls` separate search calls of `batch` queries each (CUDA events per call).
    Returns p50 / p99 latency per call: the tail-latency view of the throughput numbers."""
    import cupy as cp

    nq = xq.shape[0]
    starts = [(i * batch) % max(1, nq - batch + 1) for i in range(n_calls + warmup)]
    for s in starts[:warmup]:
        searcher.search(xq[s:s + batch], k)
    synchronize()
    a, b, ms = cp.cuda.Event(), cp.cuda.Event(), []
    for s in starts[warmup:]:
        a.record()
        searcher.search(xq[s:s + batch], k)
        b.record()
        b.synchronize()
        ms.append(cp.cuda.get_elapsed_time(a, b))
    ms = np.asarray(ms)
    return {"lat_p50_ms": float(np.percentile(ms, 50)), "lat_p99_ms": float(np.percentile(ms, 99)),
            "lat_max_ms": float(ms.max()), "lat_calls": len(ms)}


def build_timed(searcher, xb) -> dict:
    mem_before = gpu_memory_used_mb()
    t0 = time.perf_counter()
    searcher.build(xb)
    synchronize()
    return {"method": searcher.name, "device": searcher.device,
            "build_s": time.perf_counter() - t0,
            "gpu_mem_mb": gpu_memory_used_mb() - mem_before if searcher.device == "cuda" else 0.0}


def _row(searcher, extra: dict, result: dict) -> dict:
    return {"method": searcher.name, "device": searcher.device,
            "includes_transfer": searcher.includes_transfer, **extra, **result}


def _print(row: dict) -> None:
    np_ = "" if pd.isna(row.get("nprobe")) else f" nprobe={int(row['nprobe']):>3}"
    print(f"  {row['method']:<18}{np_} batch={row['batch']:>5}  qps={row['qps']:>12,.1f}  "
          f"recall@10={row['recall10']:.4f}", flush=True)


def _write(rows: list, path: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  wrote {path}")


# ---------------------------------------------------------------- section: baselines
def section_baselines(ds, args, out: Path) -> None:
    from baselines.faiss_bf import FaissFlat, FaissIVF, faiss_status
    from baselines.numpy_bf import NumpyBruteForce
    from baselines.torch_bf import TorchBruteForce

    print(f"FAISS: {faiss_status()}")
    k, nq = args.k, min(args.max_queries, ds.xq.shape[0])
    xq_host, gt = ds.xq[:nq], ds.gt[:nq]
    xq_dev = to_device(xq_host) if has_gpu() else None
    batches = [b for b in args.batches if b <= nq]
    rows, builds = [], []

    flat = [lambda: TorchBruteForce(), lambda: FaissFlat(gpu=True)]
    if not args.no_cpu:
        flat += [lambda: NumpyBruteForce(), lambda: FaissFlat(gpu=False)]
    ivf = [lambda: FaissIVF(args.nlist, gpu=True)]
    if not args.no_cpu:
        ivf += [lambda: FaissIVF(args.nlist, gpu=False)]

    def inputs(s):
        if s.device == "cuda":
            if xq_dev is None:
                raise RuntimeError("no GPU")
            return xq_dev, batches
        qn = min(args.cpu_queries, nq)
        return xq_host[:qn], sorted({b for b in batches if b <= qn} | {qn})

    for make in flat:
        try:
            s = make()
            builds.append(build_timed(s, ds.xb))
        except Exception as e:
            print(f"  skipped a flat baseline: {e}")
            continue
        xq, bs = inputs(s)
        for b in bs:
            r = _row(s, {"nprobe": np.nan}, measure_throughput(s, xq, gt, k, b, args.repeat))
            rows.append(r)
            _print(r)
        del s
        free_gpu_memory()

    for make in ivf:
        try:
            s = make()
            builds.append({**build_timed(s, ds.xb), "nlist": args.nlist})
        except Exception as e:
            print(f"  skipped an IVF baseline: {e}")
            continue
        xq, bs = inputs(s)
        b = max(bs)
        for p in args.nprobes:
            s.set_nprobe(p)
            r = _row(s, {"nprobe": p, "nlist": args.nlist},
                     measure_throughput(s, xq, gt, k, b, args.repeat))
            rows.append(r)
            _print(r)
        if s.gpu:
            pd.DataFrame({"list": np.arange(args.nlist), "size": s.list_sizes()}).to_csv(
                out / "cluster_sizes_faiss.csv", index=False)
        del s
        free_gpu_memory()

    _write(rows, out / "baselines.csv")
    _write(builds, out / "build_baselines.csv")

    flat_gpu = [r for r in rows if r["method"] == "faiss-flat-gpu"]
    if flat_gpu:
        worst = min(r["recall10"] for r in flat_gpu)
        verdict = "PASS" if worst >= 0.999 else "CHECK"
        print(f"  [{verdict}] FAISS-GPU Flat recall@10 = {worst:.4f} (target >= 0.999)")


# ---------------------------------------------------------------- section: brute (Phase 1)
T4_PEAK_BW_GBS = 320.0


def section_brute(ds, args, out: Path) -> None:
    """WarpRAG two-step brute force (tiled kernel and cuBLAS variant) on the same protocol."""
    from engine import ops
    from engine.brute import CudaBruteForce

    res = ops.topk_resources()
    pd.DataFrame(res).to_csv(out / "kernel_resources.csv", index=False)
    spills = [r["kernel"] for r in res if r.get("local_size_bytes", 0) > 0]
    print(f"  kernel resources -> kernel_resources.csv; local-memory use (spills) in: {spills or 'none'}")

    k, nq = args.k, min(args.max_queries, ds.xq.shape[0])
    xq, gt = to_device(ds.xq[:nq]), ds.gt[:nq]
    batches = [b for b in args.batches if b <= nq]
    db_bytes = ds.xb.shape[0] * ds.dim * 4
    rows, builds = [], []
    for make in (lambda: CudaBruteForce("tiled"), lambda: CudaBruteForce("cublas")):
        s = make()
        builds.append(build_timed(s, ds.xb))
        for b in batches:
            r = _row(s, {"nprobe": np.nan}, measure_throughput(s, xq, gt, k, b, args.repeat))
            calls = -(-nq // b)
            # Compulsory traffic only: the database is read at least once per call.
            r["db_read_gbs"] = db_bytes * calls / (r["total_ms"] / 1e3) / 1e9
            rows.append(r)
            _print(r)
        del s
        free_gpu_memory()

    _write(rows, out / "brute_batch.csv")
    _write(builds, out / "build_brute.csv")

    one = [r for r in rows if r["batch"] == 1 and r["method"] == "warprag-twostep"]
    if one:
        ms = one[0]["total_ms"] / one[0]["n_queries"]
        est = db_bytes / (T4_PEAK_BW_GBS * 1e9) * 1e3
        print(f"  single query: {ms:.2f} ms measured vs {est:.2f} ms memory-bound estimate "
              f"({db_bytes / 2**20:.0f} MB at {T4_PEAK_BW_GBS:.0f} GB/s) "
              f"-> {one[0]['db_read_gbs']:.0f} GB/s achieved")
    worst = min((r["recall10"] for r in rows if r["method"] == "warprag-twostep"), default=None)
    if worst is not None:
        print(f"  [{'PASS' if worst >= 0.999 else 'CHECK'}] warprag-twostep recall@10 = {worst:.4f} "
              f"(target >= 0.999)")


# ---------------------------------------------------------------- section: fused (Phase 2)
def section_fused(ds, args, out: Path) -> None:
    """Contribution A: fused distance + top-K vs both two-step variants, same run, same batches."""
    from bench.roofline import T4_RIDGE, roofline_rows
    from engine import ops
    from engine.brute import CudaBruteForce
    from engine.fused import CudaFusedBruteForce

    pd.DataFrame(ops.topk_resources()).to_csv(out / "kernel_resources.csv", index=False)
    k, nq = args.k, min(args.max_queries, ds.xq.shape[0])
    xq, gt = to_device(ds.xq[:nq]), ds.gt[:nq]
    batches = [b for b in args.batches if b <= nq]
    N, d = ds.xb.shape
    rows, builds = [], []
    makers = [lambda: CudaFusedBruteForce(), lambda: CudaBruteForce("tiled"),
              lambda: CudaBruteForce("cublas")]
    for make in makers:
        s = make()
        builds.append(build_timed(s, ds.xb))
        for b in batches:
            r = _row(s, {"nprobe": np.nan, "n_db": N, "dim": d},
                     measure_throughput(s, xq, gt, k, b, args.repeat))
            rows.append(r)
            _print(r)
        del s
        free_gpu_memory()
    _write(rows, out / "fused_batch.csv")
    _write(builds, out / "build_fused.csv")

    roof = roofline_rows(pd.DataFrame(rows), N, d, k)
    _write(roof.to_dict("records"), out / "roofline.csv")

    df = pd.DataFrame(rows).pivot_table(index="batch", columns="method", values="qps")
    print("\n  speedup of warprag-fused over:")
    for other in ("warprag-twostep", "warprag-twostep-cublas"):
        if other in df and "warprag-fused" in df:
            sp = (df["warprag-fused"] / df[other]).round(2)
            print(f"    {other:<24}" + "  ".join(f"B={b}: {v}x" for b, v in sp.items()))
    fused_roof = roof[roof["method"] == "warprag-fused"]
    for _, r in fused_roof.iterrows():
        side = "memory-bound side" if r["ai"] < T4_RIDGE else "compute-bound side"
        print(f"  fused B={int(r['batch']):>5}: AI {r['ai']:7.1f} FLOP/B ({side}), "
              f"{r['gflops']:7.0f} GFLOP/s = {100 * r['gflops'] / r['roof_gflops']:5.1f}% of its roof")
    worst = min((r["recall10"] for r in rows if r["method"] == "warprag-fused"), default=None)
    if worst is not None:
        print(f"  [{'PASS' if worst >= 0.999 else 'CHECK'}] warprag-fused recall@10 = {worst:.4f} "
              f"(target >= 0.999)")


# ---------------------------------------------------------------- section: fused_tune (Phase 2 tuning)
def section_fused_tune(ds, args, out: Path) -> None:
    """Two decomposition choices of the fused kernel, measured instead of guessed:
      1. q1 (one query per block) vs q8 (8 queries per block) at small batches
      2. minimum segment length on a small, RAG-sized database at batch 1
    """
    import cupy as cp

    from bench.timer import time_gpu
    from engine import ops
    from engine.fused import CudaFusedBruteForce

    k, nq = args.k, min(args.max_queries, 1024, ds.xq.shape[0])
    xq, gt = to_device(ds.xq[:nq]), ds.gt[:nq]
    rows = []
    for variant in ("q1", "q8"):
        s = CudaFusedBruteForce(variant=variant)
        s.build(ds.xb)
        for b in (1, 2, 3, 4, 6, 8):
            r = _row(s, {"nprobe": np.nan}, measure_throughput(s, xq, gt, k, b, args.repeat))
            rows.append(r)
            _print(r)
        del s
        free_gpu_memory()
    _write(rows, out / "fused_variants.csv")
    qps = pd.DataFrame(rows).pivot_table(index="batch", columns="method", values="qps")
    q1, q8 = qps["warprag-fused-q1"], qps["warprag-fused-q8"]
    print("\n  batch   q1 qps    q8 qps   faster")
    for b in qps.index:
        print(f"  {b:>5} {q1[b]:>8.0f} {q8[b]:>9.0f}   {'q8' if q8[b] >= q1[b] else 'q1'}")
    switch = next((int(b) for b in qps.index if q8[b] >= q1[b]), None)
    print(f"  -> q8 is faster from batch {switch}; engine currently switches at "
          f"FUSED_SMALL_BATCH = {ops.FUSED_SMALL_BATCH}"
          f"  [{'OK' if switch == ops.FUSED_SMALL_BATCH else 'UPDATE ops.FUSED_SMALL_BATCH'}]")

    # 2) segment length on a RAG-sized database (100k x 384, like the Wikipedia corpus), batch 1
    cp.random.seed(0)
    X = cp.random.standard_normal((100_000, 384), dtype=cp.float32)
    Q = cp.random.standard_normal((1, 384), dtype=cp.float32)
    xn = ops.row_norms(X)
    seg_rows = []
    for min_seg in (4096, 2048, 1024, 512, 256):
        nseg = ops.choose_nseg(1, X.shape[0], min_seg)
        st = time_gpu(lambda: ops.fused_topk(Q, X, xn, 10, variant="q1", nseg=nseg),
                      warmup=5, repeat=50)
        seg_rows.append({"n_db": X.shape[0], "dim": 384, "min_seg": min_seg, "nseg": nseg,
                         "p50_ms": st.p50_ms, "p99_ms": st.p99_ms,
                         "gbs": X.nbytes / (st.p50_ms / 1e3) / 1e9})
        print(f"  100k x 384, batch 1: min_seg={min_seg:>5} -> {nseg:>4} segments  "
              f"p50 {st.p50_ms:.3f} ms  ({seg_rows[-1]['gbs']:.0f} GB/s)")
    _write(seg_rows, out / "fused_small_db.csv")
    best = min(seg_rows, key=lambda r: r["p50_ms"])
    print(f"  -> fastest min_seg = {best['min_seg']}; engine uses MIN_SEG = {ops.MIN_SEG}")


# ---------------------------------------------------------------- section: ivf (Phase 3)
def section_ivf(ds, args, out: Path) -> None:
    """WarpRAG IVF (naive scan) vs FAISS-GPU IVF-Flat: build, list sizes, recall vs QPS over nprobe."""
    from baselines.faiss_bf import FaissIVF
    from engine.ivf import CudaIVF

    k, nq = args.k, min(args.max_queries, ds.xq.shape[0])
    xq, gt = to_device(ds.xq[:nq]), ds.gt[:nq]
    big = max(b for b in args.batches if b <= nq)
    ivf_batches = sorted({16, big} & {b for b in args.batches if b <= nq} or {big})
    rows, builds = [], []

    ours = CudaIVF(nlist=args.nlist)
    builds.append({**build_timed(ours, ds.xb), "nlist": args.nlist, **ours.build_stats})
    st = ours.list_size_stats()
    print(f"  warprag-ivf build {ours.build_stats['build_s']:.1f} s "
          f"(k-means {ours.build_stats['train_s']:.1f} s on {ours.build_stats['kmeans_n_train']:,} vectors)")
    print(f"  list sizes: mean {st['mean']:.0f}, min {st['min']}, max {st['max']} "
          f"({st['max_over_mean']:.1f}x the mean), std {st['std']:.0f}, empty {st['empty']}")
    sizes = [pd.DataFrame({"method": "warprag-ivf", "list": np.arange(args.nlist), "size": ours.list_sizes})]

    faiss = None
    try:
        faiss = FaissIVF(args.nlist, gpu=True)
        builds.append({**build_timed(faiss, ds.xb), "nlist": args.nlist})
        sizes.append(pd.DataFrame({"method": "faiss-ivf", "list": np.arange(args.nlist),
                                   "size": faiss.list_sizes()}))
    except Exception as e:
        print(f"  FAISS IVF unavailable: {e}")
        faiss = None

    for s in [ours] + ([faiss] if faiss else []):
        for b in ivf_batches:
            for p in args.nprobes:
                s.set_nprobe(p)
                r = _row(s, {"nprobe": p, "nlist": args.nlist},
                         measure_throughput(s, xq, gt, k, b, args.repeat))
                rows.append(r)
                _print(r)
    _write(rows, out / "ivf_sweep.csv")
    _write(builds, out / "build_ivf.csv")
    pd.concat(sizes).to_csv(out / "cluster_sizes.csv", index=False)
    print(f"  wrote {out / 'cluster_sizes.csv'}")

    # where the time goes inside one batch (CUDA events around each stage)
    prof = []
    for p in (4, 16, 64):
        if p not in args.nprobes:
            continue
        for _ in range(3):  # warm-up + keep the last
            ours.search(xq[:big], k, nprobe=p, profile=True)
        prof.append({"nprobe": p, "batch": big, **ours.last_profile})
        lp = ours.last_profile
        print(f"  profile nprobe={p:>2} batch={big}: coarse {lp['coarse_ms']:.2f} ms | "
              f"scan {lp['scan_ms']:.2f} ms | merge {lp['merge_ms']:.2f} ms")
    _write(prof, out / "ivf_profile.csv")

    df = pd.DataFrame(rows)
    mine = df[(df["method"] == ours.name) & (df["batch"] == big)].sort_values("nprobe")
    hit = mine[mine["recall10"] >= 0.95]
    if not hit.empty:
        r = hit.iloc[0]
        line = f"nprobe={int(r['nprobe'])}: recall@10 {r['recall10']:.4f}, {r['qps']:,.0f} q/s"
        if faiss:
            f = df[(df["method"] == faiss.name) & (df["batch"] == big) & (df["nprobe"] == r["nprobe"])]
            if not f.empty:
                line += (f"  | FAISS same nprobe: recall {f.iloc[0]['recall10']:.4f}, "
                         f"{f.iloc[0]['qps']:,.0f} q/s ({r['qps'] / f.iloc[0]['qps']:.2f}x)")
        print(f"  [PASS] first warprag-ivf point with recall@10 >= 0.95 at batch {big}: {line}")
    else:
        print(f"  [CHECK] warprag-ivf never reached recall@10 0.95 (max {mine['recall10'].max():.4f})")


# ---------------------------------------------------------------- section: balance (Phase 4)
CLUSTERINGS = {
    "kmeans": {"niter": 20},  # the normal index (Phase 3)
    # Deliberately unbalanced: centroids are random database vectors, no Lloyd
    # iterations. Dense regions keep many nearby centroids while sparse ones get
    # few, so some lists end up much longer than others.
    "skewed": {"niter": 0},
}
CHUNK_SWEEP = (128, 256, 512, 1024, 2048)


def section_balance(ds, args, out: Path) -> None:
    """Contribution B: naive vs chunked IVF scan on a normal and a skewed index.
    Throughput and per-call p50/p99 latency by batch size, a chunk-size sweep,
    and instrumented SM timelines (validated against plain kernel times)."""
    from engine import ops
    from engine.ivf import CudaIVF
    from instrument.timeline import summary, to_frame

    k, nq = args.k, min(args.max_queries, ds.xq.shape[0])
    xq, gt = to_device(ds.xq[:nq]), ds.gt[:nq]
    batches = [b for b in args.batches if b <= nq]
    big = max(batches)
    p, tb = args.balance_nprobe, min(args.timeline_batch, nq)
    rows, sweep, val, sizes = [], [], [], []

    for cname, kw in CLUSTERINGS.items():
        base = CudaIVF(nlist=args.nlist, nprobe=p, **kw)
        base.build(ds.xb)
        st = base.list_size_stats()
        print(f"\n  [{cname}] list sizes: mean {st['mean']:.0f}, max {st['max']} "
              f"({st['max_over_mean']:.1f}x mean), std {st['std']:.0f}, empty {st['empty']}")
        sizes.append(pd.DataFrame({"clustering": cname, "list": np.arange(args.nlist),
                                   "size": base.list_sizes}))
        engines = {"naive": base.with_mode("naive"), "chunked": base.with_mode("chunked", args.chunk)}

        for mode, s in engines.items():
            for b in batches:
                r = measure_throughput(s, xq, gt, k, b, args.repeat)
                lat = measure_latency(s, xq, k, b, n_calls=200 if b <= 16 else 30) if b <= 256 else {}
                rows.append({"clustering": cname, "mode": mode, "method": s.name,
                             "chunk": s.chunk if mode == "chunked" else np.nan, "nprobe": p, **r, **lat})
                extra = f"  p50 {lat['lat_p50_ms']:.3f} ms  p99 {lat['lat_p99_ms']:.3f} ms" if lat else ""
                print(f"  {cname:<7} {mode:<8} batch={b:>5}  qps={r['qps']:>11,.0f}  "
                      f"recall@10={r['recall10']:.4f}{extra}", flush=True)

        for c in CHUNK_SWEEP:
            s = base.with_mode("chunked", c)
            for b in sorted({16, big}):
                if b > nq:
                    continue
                r = measure_throughput(s, xq, gt, k, b, args.repeat)
                sweep.append({"clustering": cname, "chunk": c, "batch": b, "nprobe": p, **r})
                print(f"  {cname:<7} chunk={c:>5} batch={b:>5}  qps={r['qps']:>11,.0f}")

        for mode, s in engines.items():
            for _ in range(3):
                s.search(xq[:tb], k, profile=True)
            plain = s.last_profile["scan_ms"]
            for _ in range(3):
                s.search(xq[:tb], k, profile=True, instrument=True)
            instr = s.last_profile["scan_ms"]
            df = to_frame(s.last_timeline)
            df.to_csv(out / f"timeline_{cname}_{mode}.csv", index=False)
            sm = summary(df, ops.sm_count())
            val.append({"clustering": cname, "mode": mode, "batch": tb, "nprobe": p,
                        "scan_ms": plain, "scan_ms_instrumented": instr,
                        "overhead_pct": 100 * (instr - plain) / plain if plain else np.nan,
                        "span_ms": sm["span_us"] / 1e3, **sm})
            print(f"  timeline {cname:<7} {mode:<8} batch={tb}: {sm['blocks']} blocks, span "
                  f"{sm['span_us'] / 1e3:.2f} ms vs kernel {instr:.2f} ms (plain {plain:.2f} ms), "
                  f"SM busy {100 * sm['sm_busy_frac']:.0f}%, tail {100 * sm['tail_frac']:.0f}%, "
                  f"work per block max/mean {sm['nvec_max_over_mean']:.1f}")
        del base, engines, s
        free_gpu_memory()

    _write(rows, out / "balance.csv")
    _write(sweep, out / "chunk_sweep.csv")
    _write(val, out / "timeline_validation.csv")
    pd.concat(sizes).to_csv(out / "cluster_sizes_balance.csv", index=False)

    df = pd.DataFrame(rows)
    print(f"\n  chunked vs naive (nprobe={p}, chunk={args.chunk}):")
    for cname in CLUSTERINGS:
        d = df[df["clustering"] == cname].set_index(["mode", "batch"])
        parts = []
        for b in batches:
            sp = d.loc[("chunked", b), "qps"] / d.loc[("naive", b), "qps"]
            part = f"B={b}: {sp:.2f}x qps"
            if "lat_p99_ms" in d and not pd.isna(d.loc[("naive", b), "lat_p99_ms"]):
                part += f", p99 {d.loc[('naive', b), 'lat_p99_ms']:.2f}->{d.loc[('chunked', b), 'lat_p99_ms']:.2f} ms"
            parts.append(part)
        print(f"    {cname:<7} " + " | ".join(parts))


SECTIONS = {"baselines": section_baselines, "brute": section_brute, "fused": section_fused,
            "fused_tune": section_fused_tune, "ivf": section_ivf, "balance": section_balance}


# ---------------------------------------------------------------- main
def _meta(args, ds) -> dict:
    meta = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": paths.platform(), "dataset": repr(ds), "args": vars(args)}
    try:
        import torch
        meta["torch"] = torch.__version__
        if torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    for mod in ("cupy", "faiss"):
        try:
            meta[mod] = __import__(mod).__version__
        except Exception:
            pass
    return meta


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sift1m", help="sift1m | glove100 | synthetic:N")
    ap.add_argument("--sections", default="baselines", help=f"comma list of {sorted(SECTIONS)}")
    ap.add_argument("--quick", action="store_true", help="fewer queries and repeats (smoke run)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--batches", default="1,16,256,4096")
    ap.add_argument("--max-queries", type=int, default=4096)
    ap.add_argument("--cpu-queries", type=int, default=100)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--nprobes", default="1,2,4,8,16,32,64")
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU baselines")
    ap.add_argument("--chunk", type=int, default=512, help="chunk size for the chunked IVF scan")
    ap.add_argument("--balance-nprobe", type=int, default=16, help="nprobe for the balance section")
    ap.add_argument("--timeline-batch", type=int, default=64, help="batch size for the SM timelines")
    args = ap.parse_args(argv)
    args.batches = [int(b) for b in args.batches.split(",")]
    args.nprobes = [int(p) for p in args.nprobes.split(",")]
    args.sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    if args.quick:
        args.max_queries, args.repeat, args.cpu_queries = min(args.max_queries, 1024), 2, 32
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        ap.error(f"unknown sections {sorted(unknown)}")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    ds = datasets.load(args.dataset)
    print(ds)
    out = paths.results_dir(ds.name)
    (out / "meta.json").write_text(json.dumps(_meta(args, ds), indent=2, default=str))
    for sec in args.sections:
        print(f"\n== section: {sec} ==")
        SECTIONS[sec](ds, args, out)


if __name__ == "__main__":
    main()
