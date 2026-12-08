# Phase 5 findings: full SIFT1M evaluation on a Tesla T4

Source: `results/sift1m/` from one Kaggle "Save & Run All" run (2026-12-08; Tesla T4, CuPy 14.0.1,
PyTorch 2.11 + cu130, FAISS 1.14.1). All 7 sections finished (`meta.json`), about 19 minutes in total.
Protocol: queries already on the GPU, k = 10, median of 5 timed repeats after warm-up, 4,096 queries
(100 for CPU baselines); latency = one query per call, p50/p99 over 300 calls (CUDA events).

## 1. Exact search (brute force), SIFT1M: 1M × 128

| Method | batch 1 (q/s) | batch 16 | batch 256 | batch 4096 | recall@10 |
|---|---:|---:|---:|---:|---:|
| warprag-fused (ours) | **387** | 1,843 | 1,931 | 1,954 | 0.9993 |
| warprag-twostep (ours, tiled) | 136 | 1,984 | 2,018 | 2,015 | 0.9994 |
| warprag-twostep-cublas (ours + cuBLAS GEMM) | 405 | 3,177 | 7,836 | 8,793 | 0.9994 |
| torch-flat-gpu | 409 | 2,386 | 4,345 | 4,176 | 0.9994 |
| faiss-flat-gpu | 175 | 2,139 | 9,822 | **10,681** | 0.9993 |
| numpy-flat-cpu (4 vCPU) | 38 | 71 | 96 (b=100) | n/a | 0.999 |
| faiss-flat-cpu (4 vCPU) | 20 | 38 | 135 (b=100) | n/a | 0.999 |

* **Fused distance + top-k (Contribution A) wins where it was designed to: batch 1.** It is 2.85×
  faster than our two-step kernel and 2.2× faster than FAISS-GPU Flat, and it matches cuBLAS and PyTorch
  (0.95×). Single-query latency is 2.65 ms. The fused kernel moves only the database (516 MB per call),
  which is **200 GB/s, 62 % of the T4's 320 GB/s peak** (`roofline.csv`). At batch 1 the problem is
  memory-bound (0.5 FLOP/byte), and fusion removes the 4 MB distance matrix round trip and one kernel
  launch.
* **From batch 16 up, both of our kernels plateau at ~500 GFLOP/s (6 % of FP32 peak).** The fused
  kernel's arithmetic intensity keeps rising (8 → 2,000 FLOP/byte), so it is no longer limited by DRAM.
  It is limited by the inner loop: a shared-memory load for every FMA. cuBLAS reaches 2.25 TFLOP/s on the
  same GEMM because it uses register tiling. That is why `twostep-cublas` is 4.5× faster than fused at
  batch 4,096, and why FAISS (cuBLAS + its own k-selection) leads with 10.7k q/s. A register-tiled fused
  kernel is the obvious next step (Tier 3).
* GPU vs CPU: best GPU exact search is **80× faster** than the best CPU baseline (10.7k vs 135 q/s). Our
  fused kernel at batch 1 is 10× faster than NumPy at batch 1.

## 2. IVF (nlist = 1024), recall vs throughput

| nprobe | recall@10 (ours / FAISS) | ours, batch 4096 (q/s) | FAISS-GPU, batch 4096 | ratio | FAISS-CPU (b=100) |
|---:|---|---:|---:|---:|---:|
| 1 | 0.353 / 0.353 | 335,172 | 432,446 | 0.78 | 14,664 |
| 4 | 0.682 / 0.684 | 95,028 | 114,936 | 0.83 | 3,885 |
| 16 | 0.926 / 0.929 | 24,873 | 29,392 | **0.85** | 1,012 |
| 64 | 0.995 / 0.995 | 6,417 | 7,557 | 0.85 | 268 |

* **Our GPU k-means + IVF matches FAISS on recall (within 0.003 at every nprobe) and reaches 0.78–0.85×
  of FAISS-GPU throughput at large batch.** It is 25× faster than FAISS-CPU IVF at nprobe 16.
* Batch 16 is where we fall behind: 15.3k vs 24.1k q/s at nprobe 16 (0.63×), and 0.41× at nprobe 1.
  Our per-call fixed cost (coarse search, scan, merge = 3+ launches plus Python dispatch) matters most
  when there is little work per call.
* Where time goes (`ivf_profile.csv`, nprobe 16, batch 4,096): list scan 162 ms (98.5 %), coarse
  quantiser 2.3 ms, merge 0.08 ms. Optimising the scan is the only thing that matters.
* Build: 2.86 s on the GPU (k-means 2.44 s + assign/scatter 0.43 s), vs FAISS-GPU 1.57 s and FAISS-CPU
  31.6 s (11× slower than ours).

## 3. Load balancing (Contribution B): naive vs chunked scan, nprobe 16

The "skewed" index uses k-means with 0 iterations (random centroids), so the largest list is 7.6× the
mean (k-means: 2.9×; FAISS: 3.6×).

| Index | batch | naive q/s | chunked q/s | chunked / naive | p99 naive → chunked (ms) |
|---|---:|---:|---:|---:|---|
| k-means | 1 | 3,579 | 2,680 | 0.75× | 0.47 → 0.58 |
| k-means | 16 | 15,270 | 14,067 | 0.92× | 1.22 → 1.34 |
| k-means | 4096 | 24,872 | 24,659 | 0.99× | n/a |
| skewed | 1 | 2,216 | 2,661 | **1.20×** | **0.86 → 0.52 (−39 %)** |
| skewed | 16 | 10,509 | 11,051 | 1.05× | 1.80 → 1.83 |
| skewed | 4096 | 17,205 | 17,057 | 0.99× | n/a |

SM timeline of the scan kernel (batch 64, `timeline_validation.csv`, `fig_timeline_*.png`):

| Index, scan | blocks | SMs busy | tail (last block − median SM finish) | max block work / mean | kernel time |
|---|---:|---:|---:|---:|---:|
| k-means, naive | 1,024 | 94.6 % | 11.1 % | 2.5× | 2.84 ms |
| k-means, chunked | 2,756 | 99.5 % | 8.5 % | 1.2× | 2.75 ms |
| skewed, naive | 1,024 | 89.9 % | 16.4 % | 4.5× | 4.22 ms |
| skewed, chunked | 3,814 | 99.4 % | 8.8 % | 1.2× | 3.99 ms |

* **Chunking does what it was built for.** It caps per-block work at 1.2× the mean, raises SM
  occupancy to 99 %, halves the tail on the skewed index, and cuts batch-1 tail latency by 39 % there.
* **It is not free.** Chunking needs extra kernels to count and fill work items, plus a host sync to
  read the item count. On a well-balanced index at batch 1 this overhead costs 25 % throughput. At large
  batches the GPU already has enough blocks to balance itself (65k blocks at batch 4,096), so both scans
  are within 1 %. **Conclusion: chunk only when lists are skewed and batches are small.** An adaptive
  policy (chunk when max/mean list size × nprobe exceeds a threshold) is a cheap Tier 3 item.
* Skew costs more than imbalance: the skewed index loses 31 % throughput even at batch 4,096, where
  balance is not the issue. Queries land in the big clusters, so each one scans 47 % more vectors (mean
  1,656 vs 1,126 per block). Chunking cannot recover that work; only better clustering can.
* Chunk size barely matters between 256 and 2,048 (within 2 %). 128 is 3–4 % slower (more items, more
  merge work), so 512 is a safe default.
* The instrumentation (`%smid` + `%globaltimer` per block) changes scan time by −1.3 % to +2.3 %, which
  is within run-to-run noise. The timelines show the uninstrumented behaviour.

## 4. Single-query latency and CUDA Graphs (`latency.csv`)

| Method | p50 (ms) | p99 (ms) |
|---|---:|---:|
| warprag-ivf-naive + CUDA Graph | **0.238** | **0.360** |
| warprag-ivf-naive | 0.301 | 0.453 |
| faiss-ivf-gpu | 0.316 | 0.488 |
| warprag-ivf-chunked | 0.358 | 0.560 |
| torch-flat-gpu | 2.570 | 2.660 |
| warprag-twostep-cublas | 2.570 | 2.652 |
| warprag-fused + CUDA Graph | 2.588 | 2.608 |
| warprag-fused | 2.648 | 2.711 |
| faiss-flat-gpu | 5.866 | 6.064 |
| warprag-twostep | 7.455 | 8.009 |

* **For batch-1 IVF we beat FAISS-GPU:** 5 % lower p50 without graphs and **25 % lower with a CUDA
  Graph** (0.238 vs 0.316 ms). Capturing the whole search as one graph cuts our IVF p50 by 21 % and p99
  by 20 %, because launch and Python overhead is a large share of a 0.3 ms call.
* For the fused exact search the graph gains only 2 % (p50) and 4 % (p99): a 2.6 ms call is dominated by
  reading the database, not by launches. *(Correction to the interactive Phase 5 run, which showed −19 %
  p99. That baseline p99 of 3.12 ms was noise; this run measured 2.71 ms.)*
* Replayed results matched a normal search exactly in both cases (`graph_matches = True`).
* The chunked scan **cannot be captured**: it copies the work-item count to the host mid-search, and
  CUDA forbids that during capture. A fixed worst-case grid whose surplus blocks exit early would remove
  the sync (Tier 3).

## 5. Host ↔ device transfer (`transfer.csv`)

| batch | queries in (H2D) | results out (D2H) | share of a batch-1 IVF call |
|---:|---:|---:|---:|
| 1 | 0.044 ms (512 B) | 0.035 ms | 26 % of 0.30 ms |
| 4096 | 0.40 ms (2 MB, 5.2 GB/s) | 0.14 ms | 0.3 % of a 165 ms call |

Transfers only matter for small-batch IVF. That is the case where keeping the embedding model on the
same GPU (as the RAG pipeline does) avoids a host round trip.

## 6. Scaling to 10M vectors (synthetic, 128-d, `scale.csv`)

| N | fused p50 (ms) | two-step p50 | IVF p50 (nlist 4096, nprobe 16) | IVF batch-256 (q/s) | IVF build (s) |
|---:|---:|---:|---:|---:|---:|
| 1M | 2.72 | 7.91 | 0.43 | 63,496 | 8.5 |
| 5M | 12.27 | 39.15 | 0.83 | 17,241 | 15.4 |
| 10M | 24.32 | 76.92 | 1.34 | 8,785 | 23.9 |

* Exact search scales linearly: 8.9× the time for 10× the data. At 10M the fused kernel still streams
  5.1 GB at **210 GB/s**.
* IVF grows sub-linearly at batch 1: 3.1× the time for 10× the data, because fixed per-call cost dominates
  at 1M. So the exact-to-IVF gap widens from 6× at 1M to 18× at 10M.
* 10M × 128 float32 (5.1 GB) fits on the 16 GB T4 for every method, IVF build included (it briefly holds
  two copies of the data).

## 7. Memory (`table_build_memory.md`): measurement fixed, numbers to be re-taken

Two harness bugs inflated the memory columns of this run. Both are fixed in `bench/run_bench.py`:

* `build_timed` read driver-level memory while CuPy still held freed blocks in its cache (the uploaded
  copy of the base vectors, k-means scratch). So `warprag-ivf-naive` shows 1,084 MB, but the index only
  holds ~500 MB: reordered vectors 488 MiB + norms + ids + centroids. The fix returns cached blocks
  before both readings.
* `scale` counted every live CuPy array, including ~0.52 GB that an earlier section left alive. So every
  `index_gb` value is 0.52 GB too high; the true values are about 0.52 / 2.58 / 5.16 GB for exact search
  at 1M / 5M / 10M. The fix subtracts a baseline. Each section now also logs "CuPy memory still in use" so
  the leftover can be traced on the next run.

Exact-search rows (494 MB for SIFT1M = 488 MiB of vectors + 4 MiB of norms) were measured correctly.
FAISS-GPU Flat's 2,038 MB includes FAISS's own pre-allocated scratch memory.

## 8. End-to-end RAG (from the interactive runner, 100k Simple-Wikipedia passages)

embed 7.6 ms | **search 1.39 ms** | generate 979 ms (Qwen2.5-0.5B) | total 988 ms. Vector search is
0.14 % of the answer latency. This is the Amdahl's-law point for the report: once search is on the
GPU, generation dominates, and further search speed-ups matter only at high query rates or much larger
corpora.

## Claims for the report, at a glance

1. The fused distance + top-k kernel is 2.85× faster than a two-step kernel at batch 1. It reaches 62 % of
   DRAM peak and matches cuBLAS/PyTorch on single-query latency.
2. Above batch 16, both of our kernels are limited by shared-memory loads at ~500 GFLOP/s.
   Library GEMMs (cuBLAS, FAISS) win by 4–5× there.
3. Our GPU IVF matches FAISS recall and reaches 0.85× of FAISS throughput at large batches. With CUDA
   Graphs, its batch-1 latency is 25 % lower than FAISS.
4. Chunked scanning fixes SM imbalance (busy 90 → 99 %, tail halved, p99 −39 % on a skewed index at
   batch 1). It costs throughput on balanced indexes, so it should be applied adaptively.
5. In a full RAG pipeline, GPU search is no longer the bottleneck.
