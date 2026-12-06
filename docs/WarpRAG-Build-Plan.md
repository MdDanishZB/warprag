# WarpRAG Build Plan

**WarpRAG: A GPU-Accelerated Vector Search Engine with Fused Top-K Selection and Load-Balanced IVF Scanning**

Parallel Architecture & GPU Programming: course project prototype

---

## 1. Goal

Build a from-scratch GPU vector search engine (exact brute force + approximate IVF) on a T4 GPU, with two measured research contributions, compare it against FAISS-GPU, and present it through an interactive **WarpRAG Performance Lab** with a RAG chatbot on top.

| Dimension | What the project delivers |
|---|---|
| Research | Two custom CUDA optimizations: fused distance + top-k, and load-balanced IVF scanning |
| Architecture | Visible use of parallelism, memory hierarchy, synchronization and load balancing |
| Application | Interactive vector-search and RAG performance lab |

**Contribution statement:** *"A fused, load-balanced IVF search engine for commodity GPUs."*

**Guiding principle:** the two CUDA contributions must be correct, well measured and clearly explained. The dashboard, visualizations and chatbot exist to make them easy to see.

---

## 2. Research questions

1. **Contribution A (fused distance + top-k):** At what query batch size does removing the intermediate distance writes/reads and extra kernel launches outweigh the data reuse of a matrix-multiplication-style two-step approach?
2. **Contribution B (load-balanced IVF):** How much do uneven IVF cluster sizes hurt throughput and tail latency on a GPU, and how much does splitting lists into fixed-size chunks recover?

Note for the comparison with FAISS: FAISS already processes brute-force search in tiles and never stores the full query × database distance matrix. Contribution A is measured against **your own two-step implementation** (separate distance and top-k kernels). FAISS is the optimized reference point, not the strawman.

---

## 3. Key choices

| Item | Choice | Reason |
|---|---|---|
| Kernels | CUDA C++ in `.cu` files, loaded with CuPy `RawModule` | Real CUDA (shared memory, warp shuffles, atomics) with no build system; runs on Colab/Kaggle |
| Glue and baselines | Python, NumPy, PyTorch, `faiss-gpu-cu12` | Standard tools; FAISS is the state-of-the-art reference |
| Hardware | Colab or Kaggle T4: 40 SMs, 16 GB, ~320 GB/s, ~8.1 TFLOPS FP32 | Free; commodity GPU is part of the research angle |
| Main dataset | SIFT1M: 1M × 128, 10k queries with exact ground truth | Standard benchmark |
| Second dataset (optional) | GloVe-100 | Harder distribution; more skewed clusters |
| Demo corpus | ~100k Simple English Wikipedia passages, `all-MiniLM-L6-v2` (384-d, normalized) | Small enough to embed on Colab |
| Generator LLM | Qwen2.5-0.5B-Instruct (FP16); 1.5B if memory allows | Fits alongside the index on a T4 |
| Top-k sizes | C++ template `template<int K>`, instantiated for K = 1, 10, 16, 32, 64 | K=10 search, K=nprobe coarse search, K=1 k-means |
| Precision | FP32 for all main results | Correctness first; FP16 is a stretch goal |
| Compiler flags | No `--use_fast_math` for main results | Keeps distances accurate; fast math is an optional later experiment |

---

## 4. Scope tiers

| Tier | Contents | Rule |
|---|---|---|
| **Tier 1: must complete** (research core) | CUDA brute force · fused distance + top-k · IVF build and naive scan · chunked load-balanced scan · correctness tests · FAISS benchmarking | Nothing else matters if this is not done |
| **Tier 2: strong demonstration** | WarpRAG chatbot · live benchmark race · nprobe quality slider · SM timeline · performance dashboard · Amdahl and synchronization analysis · minimal 1M/5M/10M scale measurement · CUDA Graphs (if batch-1 latency is reported) | Built on top of Tier 1 |
| **Tier 3: extra syllabus coverage** | Numba CUDA baseline · MPI distributed search · full scale tab · register-tiled fused kernel · FP16 / INT8 storage · adaptive probing | Only after Tier 1 is stable |

**Scope freeze rule:** if Tier 1 is not complete and correct when Phase 4 ends, drop all of Tier 3 without further discussion.

---

## 5. Repository layout

```
warprag/
  kernels/        distance.cu  topk.cu  fused_topk.cu  kmeans.cu
                  ivf_build.cu  ivf_scan.cu  ivf_scan_chunked.cu  merge.cu
  engine/         cuda_loader.py  brute.py  fused.py  kmeans.py  ivf.py  graphs.py
  instrument/     timeline.py          # reads SM id + timestamps, builds Gantt data
  bench/          datasets.py  ground_truth.py  timer.py  run_bench.py  plots.py
  baselines/      numpy_bf.py  torch_bf.py  faiss_bf.py  numba_bf.py
  tests/          test_topk.py  test_brute.py  test_ivf.py
  rag/            build_corpus.py  embed.py  generate.py
  app/            dashboard.py        # Gradio WarpRAG Performance Lab
  mpi/            distributed_search.py   # Tier 3
  notebooks/      colab_runner.ipynb
  results/        *.csv  *.png
```

---

## 6. Phases

### Phase 0: Setup, baselines and a working RAG app (demo-first)

The application works from day one; later phases replace its search engine piece by piece.

**Build**
- Colab/Kaggle notebook: clone repo, install `cupy-cuda12x`, `faiss-gpu-cu12`, `torch`, `sentence-transformers`, `gradio`; check `nvidia-smi`. Test the FAISS install first; fall back to Kaggle or FAISS-CPU if it fails.
- `bench/datasets.py`: `.fvecs`/`.ivecs` reader for SIFT1M; cache as `.npy` on Google Drive.
- `engine/cuda_loader.py`: loads a `.cu` file into `cupy.RawModule`, returns kernels by name.
- **Template smoke test:** a tiny `template<int K>` kernel instantiated through CuPy `name_expressions`, to prove the mechanism works before the engine depends on it.
- `bench/timer.py`: CUDA-event timing, warm-up runs, median and p99 of repeats.
- Baselines: NumPy brute force (on a subset), PyTorch matmul + `topk`, FAISS `IndexFlatL2` / `IndexIVFFlat` (CPU and GPU).
- RAG vertical slice: corpus → embeddings → **PyTorch brute-force search** → retrieved passages → LLM answer, in a basic Gradio app.

**Done when**
- FAISS-GPU Flat reaches recall@10 ≥ 0.999 on SIFT1M; baseline numbers saved to `results/baselines.csv`.
- The RAG app answers a question end to end.
- First plot generated from the benchmark CSV (plots are produced from the first phase onward).

---

### Phase 1: Exact brute-force search in CUDA

**Build**
- `distance.cu`: tiled shared-memory kernel computing `‖x‖² − 2 q·x`. The `‖q‖²` term is dropped (it does not change ranking); database norms are precomputed once. Coalesced row-major loads.
- `topk.cu` (**warp-select**): one warp per query; each lane keeps a sorted K-entry queue in registers while striding over the distance row; final merge uses K rounds of warp arg-min with `__shfl_xor_sync`, the winning lane pops its head.
  - Fully unroll queue insertion (`#pragma unroll`) so the queue stays in registers.
  - Check for register spills with `-Xptxas -v`.
- `engine/brute.py`: `search(queries, k)` = distance kernel → top-k kernel.
- Swap the RAG app's PyTorch search for this engine.

**Tests**
- Top-k on tiny random inputs vs `torch.topk`, comparing **distances** (ties at equal distance may legitimately swap indices).
- Full SIFT1M run against ground truth.

**Done when**
- Recall@10 ≥ 0.999 on SIFT1M.
- Measured single-query time compared with the memory-bound estimate (512 MB ÷ 320 GB/s ≈ 1.6 ms).
- The RAG app runs on your own CUDA brute force.

---

### Phase 2: Contribution A, fused distance + top-k

**Build** (`fused_topk.cu`)
- **Simple fused kernel (Tier 1):** grid = (query tiles) × (database segments). Each block loads a tile of database vectors into shared memory; each warp owns one query, computes distances for the tile and inserts directly into its register top-k queues. The full distance matrix is never written; each (query, segment) writes only K partial results, and `merge.cu` reduces segments to the final top-k.
- Choose the segment count so that small batches still occupy all 40 SMs.
- **Register-tiled fused kernel (Tier 3, optional):** each thread computes a small tile (e.g. 4 queries × 4 vectors) for reuse across queries, then inserts into top-k queues.

**Measure**
- Simple fused vs two-step (Phase 1) vs FAISS Flat at batch sizes 1, 16, 256, 4096 (plus the register-tiled version if built).
- Bytes moved: two-step = database read + write and re-read of the distance buffer; fused = database read + small output.
- Effective bandwidth and GFLOPS from timings (Nsight Compute counters if the platform allows them).
- **Roofline chart** for the T4 (ridge ≈ 25 FLOP/byte for FP32) with each kernel plotted per batch size.

**Expected result to test, not assume:** fused wins at small batches (memory-bound); two-step or GEMM-style computation may win at large batches (compute-bound). Report the crossover.

**Done when**
- Fused kernel reaches recall@10 ≥ 0.999.
- Roofline chart and speedup-vs-batch-size chart exist.

---

### Phase 3: IVF index (GPU k-means, build, naive search)

**Build**
- `kmeans.cu`: assignment step reuses the fused kernel with K = 1 against centroids; update step uses `atomicAdd` of vectors and counts into centroid sums, then divides.
  - Train on a 100k–200k sample, nlist = 1024 (also try 4096), about 20 iterations, fixed random seed.
  - **Reseed empty clusters** from the largest cluster.
  - Note: floating-point `atomicAdd` order varies, so centroids can differ slightly between runs even with a fixed seed. Document this.
- IVF build: assign all vectors, count per list, prefix sum for offsets (`cupy.cumsum`, or a hand-written block scan kernel for extra marks), scatter vectors into a contiguous reordered array plus an `ids` array.
- Coarse search: fused top-k over centroids with K = nprobe. Supported nprobe values follow the compiled K values (1, 10, 16, 32, 64); for other values, run the next larger K and keep the first nprobe results.
- `ivf_scan.cu` **naive mapping**: one block per (query, probed list) scans the whole list and writes a partial top-k; `merge.cu` merges the nprobe partials per query.
- Add IVF and an nprobe control to the RAG app.

**Measure**
- Cluster-size histogram (shows the imbalance).
- Build time vs FAISS.
- Recall@10 vs QPS curve for nprobe = 1, 2, 4, 8, 16, 32, 64, plotted next to FAISS-GPU IVFFlat with the same nlist.

**Done when**
- IVF reaches recall@10 ≥ 0.95 at some nprobe.
- The curve sits on the same plot as FAISS.

---

### Phase 4: Contribution B, load-balanced IVF scanning + SM timeline

**Build**
- `ivf_scan_chunked.cu`: split each probed list into fixed-size chunks (try 256 / 512 / 1024 vectors).
- Build a flat work list of `(query, list, chunk_start)` on the GPU: count chunks per (query, probe) → prefix sum → fill. One block (or warp) per work item, so blocks do roughly equal work.
- Merge partial top-ks per query (reuse `merge.cu` with an offsets array, since the number of partials now varies per query).

**SM timeline instrumentation** (evidence for contribution B)
1. **First, workload counts:** record vectors scanned per block; plot their distribution for naive vs chunked. This shows the imbalance even without timings.
2. **Then timing:** each block records its SM id and start/end times with inline PTX:
   ```cuda
   asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
   asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
   ```
3. `instrument/timeline.py` builds a Gantt chart: one row per SM, with **stacked lanes for blocks running concurrently on the same SM** (an SM runs several blocks at once).
4. **Validation:** (a) the earliest block start to the latest block end should roughly match the kernel's measured duration; (b) compare instrumented vs uninstrumented kernel times and report the overhead.
5. Use a large enough batch for the visualization that blocks run for many microseconds, so timer resolution does not blur short blocks.
6. Note in the report: the timeline shows block scheduling and workload distribution, not full GPU utilization or occupancy.

**Measure**
- Naive vs chunked: QPS at batch 1 / 16 / 256 / 4096; **p50 and p99 latency** at batch 1 and 16.
- Chunk size sweep.
- A deliberately skewed clustering (fewer k-means iterations, or GloVe-100) to make the effect clearly visible.

**Done when**
- Charts show throughput and p99 latency for both mappings, plus the SM timeline for both.
- A written explanation of when chunking helps (skewed lists, small batches) and when its extra merge cost does not pay off.

**Scope checkpoint:** Tier 1 must be complete and correct here. If not, drop Tier 3.

---

### Phase 5: Full evaluation

**Benchmark protocol**
- **Throughput test:** 4,096 queries processed in controlled batches (1, 16, 256, 4096).
- **Single-query latency test:** queries issued one at a time; report p50 and p99.
- Report **kernel time** and **host↔device transfer time separately**, and label CPU and GPU results clearly.
- Same GPU, FP32, same nlist/nprobe for every method; warm-up runs; median of ≥ 10 runs; report variance.

**CUDA Graphs** (Tier 2 if batch-1 latency is a headline result)
- Capture the IVF search sequence (coarse search → scan → merge) as a CUDA Graph via CuPy stream capture; test that capture works with your CuPy version first.
- Report batch-1 latency with normal launches vs graph replay. Graphs reduce launch overhead, not the kernels' own compute time.

**Minimal scale measurement** (Tier 2, supports the Amdahl argument)
- Brute-force and IVF latency at 1M, 5M and 10M synthetic 128-d vectors.
- **Memory budget:** 10M × 128 × 4 B = 5.12 GB for the database. A two-step distance buffer for 256 queries × 10M vectors would need ~10 GB more, which does not fit with the database on a 16 GB T4. At this scale the two-step version must process the database in segments or use small batches; the fused kernel needs no such buffer. Check memory before each run.

**Figures** (all regenerated by `bench/run_bench.py` + `bench/plots.py` in one command)
1. Recall@10 vs QPS: brute, fused brute, IVF naive, IVF chunked, FAISS Flat, FAISS IVF (main result).
2. QPS vs batch size (log–log).
3. Roofline (Phase 2).
4. Cluster-size histogram + naive vs chunked p99 + SM timelines.
5. Latency vs database size (1M / 5M / 10M).
6. Memory footprint and index build time table.

**Done when:** every figure for the report regenerates from one command.

---

### Phase 6: WarpRAG Performance Lab (demo)

A Gradio dashboard with five tabs. The search engine must be visible, not hidden behind the LLM.

| Tab | What it shows | Notes |
|---|---|---|
| **1. Chatbot** | Question → retrieved passages → answer; toggle WarpRAG / FAISS; latency breakdown (embed / search / generate) | The opening hook |
| **2. Benchmark race** | NumPy CPU, PyTorch, FAISS-GPU, WarpRAG (and Numba if built): QPS, p50/p99 latency, recall@10 | Two separate runs: batched throughput and single-query latency |
| **3. SM timeline** | Gantt chart of blocks per SM, naive vs chunked IVF, side by side | Signature visualization for contribution B |
| **4. Quality slider** | nprobe slider showing recall@10, search latency, retrieved passages and the generated answer together | Use 2–3 questions **validated in advance** where low nprobe visibly changes retrieval; never cherry-pick misleading examples |
| **5. Scale** | Latency and memory at 1M / 5M / 10M vectors | Minimal version in Tier 2; full interactive version in Tier 3 |

**Reliability for the live presentation**
- All plots can render from saved CSVs without a GPU.
- Record a ~2-minute screen capture of every tab as a backup (Colab may not give you a GPU on the day; Gradio share links expire).
- Benchmarks and the LLM can run in separate sessions if GPU memory is tight.

**Optional mini-evaluation of RAG quality:** 50–100 questions whose source passage is known; report retrieval hit-rate and answer accuracy at the nprobe giving recall ≈ 0.99 vs ≈ 0.90.

**Done when:** the dashboard runs end to end in Colab with a share link, and the backup recording exists.

---

### Phase 7: Extra syllabus coverage (Tier 3, only if Tier 1 is stable)

| Item | Unit | Minimal version |
|---|---|---|
| **Numba CUDA baseline** | V | ~30-line brute-force distance kernel; compare lines of code, development effort, latency and throughput against CUDA C++ and PyTorch |
| **MPI distributed search** | IV | First a CPU-only `mpi4py` version: two processes, each searches half the database, `Gather`, then merge into the global top-k. Then, if the environment supports it, one GPU per process on Kaggle 2×T4. Install OpenMPI and run `mpirun --allow-run-as-root` (notebooks run as root). Compare gather-then-merge with a tree reduction |
| **Full scale tab** | III | Interactive version of the 1M–10M measurements |
| **Register-tiled fused kernel** | III | See Phase 2 |
| **FP16 / INT8 storage** | III | Memory saved vs recall lost |
| **Adaptive probing** | III | Stop probing when the next centroid is farther than the current k-th distance |

---

### Phase 8: Report and presentation

**Report (IEEE format)**
- Introduction, related work (from the literature review), design of each kernel with the syllabus concept it uses, experiments, results, limitations.
- Every claim backed by a figure from Phase 5.

**Syllabus mapping (one slide)**

| Unit | Where it appears |
|---|---|
| I: Quantitative design | Roofline, memory-bound estimate, **Amdahl's law** on the end-to-end RAG latency (measured, not assumed) |
| II: Synchronization | Code snippets from your kernels: warp shuffles (lane communication), `__syncthreads()` (shared-memory tiles), `atomicAdd` (k-means centroid sums) |
| III: GPU architecture and CUDA | Tiling, coalescing, registers, warps, occupancy, SM scheduling |
| IV: Parallel algorithm design | Decomposition, load balancing (contribution B), prefix sums; MPI if built |
| V: Applied GPU programming | PyTorch, FAISS, Numba (if built), the RAG application |

**Amdahl slide:** show measured times for embedding, search and generation. At 100k passages, a faster search barely changes total time; as the database grows to millions of vectors, search becomes a large fraction, so a faster search becomes valuable. This explains why the project optimizes retrieval rather than the whole pipeline.

**Presentation flow (12–15 minutes)**

| Time | Content |
|---|---|
| 0:00–0:30 | Live chatbot question (hook) |
| 0:30–2:00 | Problem and Amdahl's law |
| 2:00–3:30 | Architecture and GPU execution |
| 3:30–5:30 | Contribution A: fused distance + top-k |
| 5:30–7:30 | IVF and contribution B: load balancing |
| 7:30–9:30 | Results and FAISS comparison |
| 9:30–12:30 | Live Performance Lab demo |
| 12:30–14:00 | Limitations and conclusion |

**Live demo order:** natural-language question and passages → benchmark race → naive vs chunked SM timeline → nprobe quality slider.

**Viva preparation:** use the viva questions in `Project 2 deep dive.md`, plus:
- Why does the fused kernel win at small batches but not necessarily at large ones?
- How did you validate the SM timeline, and what can it not show?
- Why did you need multiple K template instantiations?
- What does CUDA Graph replay remove, and what does it not?

---

## 7. Correctness criteria

| Check | Target |
|---|---|
| Exact search (brute, fused) vs ground truth | Recall@10 ≥ 0.999 |
| IVF | Recall@10 ≥ 0.95 at a reported nprobe |
| Individual distances vs NumPy (FP64 reference) | Relative error within a small tolerance |
| Top-k unit tests | Compare distances, not exact indices (ties may swap) |

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Warp-select bugs | Test on tiny inputs vs `torch.topk` first; keep a simple shared-memory sort as fallback |
| Template instantiation issues in CuPy | Phase 0 smoke test before the engine depends on it |
| `faiss-gpu-cu12` won't install | Use Kaggle, or FAISS-CPU + PyTorch as the GPU baseline |
| Colab disconnects | Save `.npy` data, indexes and CSVs to Drive; resumable scripts |
| Noisy timings | Warm-ups, median of many runs, report variance |
| GPU memory at 10M vectors | Check the memory budget first; segment the database for the two-step version |
| Instrumentation distorts timings | Report instrumented and uninstrumented times separately |
| LLM uses too much GPU memory | Use the 0.5B model; run benchmarks and the demo in separate sessions |
| No GPU on presentation day | Plots from CSVs + recorded backup video |
| Not beating FAISS | Expected in places; explain where and why each method wins |
| Scope creep | Tier system + scope freeze rule at the end of Phase 4 |

---

## 9. Minimum viable prototype

If everything goes wrong, this is still a complete project:

- Phases 0–4 (brute force, fused kernel, IVF, chunked IVF) with correctness tests
- Recall–QPS curve against FAISS and the roofline chart
- Chatbot tab and quality slider

Cut in this order: Tier 3 items → scale tab → CUDA Graphs → SM timing (keep workload counts) → second dataset.
