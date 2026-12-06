# Project 2: GPU Vector Search Engine for RAG

You build the retrieval engine behind an AI chatbot from scratch on a GPU, then show where it matches or beats FAISS-GPU and why, using the hardware concepts from Units III–V.

## Research question and title

**Working title:** *"Fused, Load-Balanced Approximate Nearest-Neighbour Search on Commodity GPUs for Retrieval-Augmented Generation"*

**Question:** On a low-cost GPU (T4), how close can a from-scratch search engine get to FAISS-GPU on the recall–throughput trade-off, and which hardware effects decide where each method wins?

A RAG chatbot turns a question into a vector (an embedding), finds the most similar document vectors, and hands those passages to a language model. The search step must scan millions of vectors in milliseconds, so it is a pure parallel-architecture problem: memory bandwidth, data layout, warp-level selection and load balancing.

The work builds up in three stages:

1. **Exact search:** compare the query with every vector (brute force).
2. **Approximate search:** k-means splits the database into clusters (an IVF index), and each query scans only the nearest few.
3. **Your own improvements:** the novel contributions below, each measured against FAISS.

## At a glance

&#91;embedded content: RAG search pipeline · offline index build and online query path\]

The index is built once offline. Each question then passes through embedding, cluster search, list scanning and merging before the LLM sees the top passages.

## The architecture insight

The core of the project is that the same search is **memory-bound for one query and compute-bound for a large batch**, and the best kernel changes at the crossover.

Squared distance expands into a matrix product, so a batch of queries against the whole database becomes one GEMM plus two cheap norm terms:

```latex
\lVert q - x \rVert^2 = \lVert q \rVert^2 - 2\, q^\top x + \lVert x \rVert^2
```

Rough T4 estimates for SIFT1M (1M vectors × 128 dims, FP32 = 512 MB):

- **One query:** the kernel must read all 512 MB. At about 320 GB/s that is at least 1.6 ms per query, however fast the arithmetic.
- **Batch of B queries:** arithmetic intensity grows to roughly B/2 FLOP per byte. The T4's FP32 ridge point is about 25 FLOP/byte, so above roughly 50 queries per batch the work turns compute-bound and tensor cores (FP16) start to matter.
- **Hidden cost:** 1,000 queries × 1M vectors produce a distance matrix of 10⁹ floats, which is 4 GB written and read back just to pick the top 10. Fusing distance and top-k selection removes that traffic. It's the same idea FlashAttention uses.

Approximate search attacks the 512 MB read directly. With 4,096 clusters and 16 probed per query, each query scans about 0.4% of the database, at the cost of some missed neighbours (recall below 100%).

Verify these estimates against your measurements. The gap between the estimate and the measurement is itself a result worth reporting.

## Components to build

| # | Kernel | What it does | Syllabus concept it exercises |
| --- | --- | --- | --- |
| 1 | Batched distance | Tiled GEMM of queries × database, plus norms; FP16 tensor-core version optional (WMMA) | Shared-memory tiling, coalescing, registers (III) |
| 2 | Top-k selection | Three versions: `torch.topk` baseline, bitonic sort in shared memory, and warp-select (per-thread register queues merged with warp shuffles, as in the FAISS paper) | Warps, shuffles, divergence (III) |
| 3 | Fused distance + top-k | Computes distances tile by tile and keeps a running top-k, never writing the full distance matrix | Memory hierarchy, roofline (I, III) |
| 4 | GPU k-means | Assignment step reuses kernels 1–2 with k = 1; update step uses atomicAdd, or sort-by-key plus segmented reduction | Atomics, reductions (III) |
| 5 | IVF index build | Assigns vectors to clusters, computes list offsets with a parallel prefix sum, then reorders vectors so each list is contiguous | Scan, decomposition (IV) |
| 6 | IVF search | Finds the nearest clusters, then scans the chosen lists; compare one block per (query, list) against splitting long lists into fixed-size chunks | Load balancing, mapping (IV) |
| 7 | Top-k merge | Merges partial results across probed lists, and across GPUs or processes | Reductions, collectives (IV) |

Write kernels in CUDA C++ loaded through CuPy `RawKernel`, or in Numba CUDA if you prefer staying in Python. Check every kernel against exact results from NumPy before timing it.

## Novel contributions (pick 2–3)

These turn a reimplementation into research. **Recommended set: A + B, plus E if you want strong MPI coverage, with F as the demo.**

- **A. Fused distance + top-k kernel.** Measure DRAM traffic and speed against the two-step approach across batch sizes, and show the gain on a roofline chart.
- **B. Load-balanced IVF scanning.** k-means clusters come out uneven in size, so some thread blocks finish long after others. Split long lists into fixed-size work chunks and measure the effect on throughput and on tail (p99) latency.
- **C. Adaptive probing per query.** Instead of a fixed number of probed clusters, stop when the next cluster's centroid is clearly farther than the current k-th best result. Compare recall–throughput curves with fixed probing. Related published work: learned adaptive early termination (Li et al., SIGMOD 2020).
- **D. Precision study.** Store vectors in FP32, FP16 and INT8 (scalar quantization). Measure memory, speed and recall loss for each.
- **E. Distributed search with MPI.** Shard the database across Kaggle's two T4s, or across mpi4py processes. Each shard returns a local top-k, then a collective merges them with a custom reduction. Compare gather-then-merge with a tree reduction, and overlap the merge with the next batch's search.
- **F. End-to-end RAG impact.** Build a small QA set where each question's source passage is known. Measure whether a drop in recall@10 from 0.99 to 0.90 actually hurts answer quality, and break total latency into embedding, search and generation.

## Evaluation plan

The headline result is a **recall@10 vs queries-per-second curve**, one line per method, drawn by sweeping the number of probed clusters, as on ann-benchmarks.com. A method beats another when its curve lies above and to the right.

**Metrics**

- Recall@10 against exact ground truth
- Throughput (queries per second) at batch sizes 1, 16, 256 and 4,096
- Latency at batch size 1: median (p50) and tail (p99)
- Index build time and GPU memory footprint
- Achieved memory bandwidth as a share of the T4's peak

**Baselines**

| Baseline | Why it's there |
| --- | --- |
| NumPy brute force (CPU) | Shows the gain from moving to a GPU |
| PyTorch matmul + `topk` (GPU) | The obvious few-lines approach to beat |
| FAISS-CPU `IndexFlatL2`, `IndexIVFFlat` | Strong CPU reference |
| FAISS-GPU `GpuIndexFlatL2`, `GpuIndexIVFFlat` | The state of the art you compare against, using the same cluster count and probes |

**Datasets**

- **SIFT1M:** 1M vectors, 128 dimensions, with 10,000 queries and exact ground truth included.
- **GloVe-100:** word vectors, a harder distribution than SIFT.
- **Your own RAG corpus:** Simple English Wikipedia passages embedded with `all-MiniLM-L6-v2` (384 dimensions).

**Fairness rules:** same GPU, precision and parameters for every method; warm-up runs, then the median of repeated runs; state whether host–GPU transfer time is included.

## Tech stack

Everything is free and runs on Google Colab or Kaggle (T4; Kaggle also offers 2× T4).

- **Kernels:** CUDA C++ through CuPy `RawKernel`, or Numba CUDA
- **Baselines and glue:** PyTorch, `faiss-gpu`, NumPy
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Answer generation:** a small instruct model such as Qwen2.5-1.5B-Instruct in FP16 via Hugging Face `transformers`
- **Distributed part:** `mpi4py`
- **Profiling:** Nsight Systems for timelines; Nsight Compute where your platform allows hardware counters (if not, compute effective bandwidth yourself)
- **Demo:** Gradio or Streamlit. Ask a question; see the retrieved passages, the answer, and a latency breakdown with a switch between your engine and FAISS.

## 8-week plan

| Week | Work | Checkpoint |
| --- | --- | --- |
| 1 | Read the FAISS GPU paper (Johnson, Douze & Jégou) and the IVF/product-quantization basics; set up Colab with CuPy and FAISS; load SIFT1M | FAISS baselines reproduced |
| 2 | Kernel 1 (tiled distance) and the `torch.topk` pipeline; exact brute-force search working | Recall@10 = 1.0, first timings |
| 3 | Kernel 2: bitonic and warp-select top-k; roofline estimates vs measurements | Brute force within reach of FAISS Flat |
| 4 | Kernels 4–5: GPU k-means and IVF build | Index builds; cluster-size histogram |
| 5 | Kernel 6: IVF search, both scan strategies; first recall–QPS curves | IVF curve next to FAISS IVF |
| 6 | Novel contributions A and B (fused kernel, load-balanced scan); E if chosen | Contribution results with charts |
| 7 | RAG corpus, end-to-end pipeline (F), Gradio demo | Working chatbot demo |
| 8 | Paper-style report (IEEE format), slides, rehearsal | Submission |

**If time runs short:** drop the bitonic sort and contribution E; brute force + IVF + contribution A is still a complete project.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Your kernels don't beat FAISS-GPU | That's fine and expected in places. The research value is explaining *where* and *why* each wins; aim to beat the PyTorch baseline and get close to FAISS. |
| Warp-select is tricky to debug | Get the bitonic version correct first; test warp-select on tiny inputs against `torch.topk`. |
| Colab session disconnects | Save indexes and results to Google Drive after each run; keep experiments as resumable scripts. |
| Timing noise on shared cloud GPUs | Warm-up runs, median of many runs, report variance. |
| `faiss-gpu` install trouble | Try the pip wheel matching your CUDA version, or Kaggle where conda works; fall back to FAISS-CPU plus PyTorch as the GPU baseline. |
| LLM part eats GPU memory | Run generation separately from benchmarks, or use a smaller model; the search engine is the project, the LLM is only the demo. |

## Viva questions to prepare for

1. Why is single-query search memory-bound, and at what batch size does it turn compute-bound on a T4?
2. How does the distance expansion turn search into a GEMM, and why does that help?
3. Why does writing the full distance matrix hurt, and how does your fused kernel avoid it?
4. How does warp-select use registers and warp shuffles instead of shared memory?
5. What decides the number of clusters and probes, and what is the trade-off?
6. Why do uneven cluster sizes cause load imbalance, and how did you fix it?
7. How did you merge top-k results across shards, and which MPI collective fits?
8. Did lower recall actually hurt the chatbot's answers? What does that mean for deployment?
