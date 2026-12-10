# WarpRAG

A GPU vector search engine for retrieval-augmented generation, written from scratch in CUDA for the Parallel Architecture & GPU Programming course. The full plan is in [`../WarpRAG-Build-Plan.md`](../WarpRAG-Build-Plan.md).

**Status:**
- Phase 0 (setup, baselines, RAG vertical slice): done and verified on a Kaggle T4.
- Phase 1 (CUDA brute force: tiled distance + warp-select top-k): done and verified on Kaggle.
- Phase 2 (Contribution A, fused distance + top-k): done, measured and tuned on Kaggle.
- Phase 3 (GPU k-means, IVF build, naive IVF scan): done and verified on Kaggle.
- Phase 4 (Contribution B, load-balanced chunked scan and SM timeline): done and measured on Kaggle. **Tier 1 complete.**
- Phase 5 (full evaluation, CUDA Graphs, scale, transfer): done on a Kaggle T4; results in `results/sift1m/`, findings in [docs/phase5_findings.md](docs/phase5_findings.md).
- Phase 6 (WarpRAG Performance Lab dashboard): built and checked offline on the saved results; the live run and the `results/demo/` snapshot on a Kaggle T4 are next.
- Contribution C (learned, query-adaptive IVF on the GPU, branch `adaptive-ivf`): done and measured on SIFT1M and on the Wikipedia corpus with SQuAD questions. Write-up: [docs/contribution_c.md](docs/contribution_c.md).

## Layout

```
warprag/
  kernels/      CUDA C++ (.cu), compiled at runtime by CuPy/NVRTC
                common.cuh   shared device helpers + warp-select queue (LaneQueue, warp_merge_write)
                smoke.cu     Phase 0 toolchain check
                distance.cu  row norms + shared-memory tiled distance kernel (Phase 1)
                topk.cu      warp-select top-K, one warp per (row, split) (Phase 1)
                merge.cu     merge partial top-K lists per query (Phase 1, reused later)
                fused_topk.cu  fused distance + top-K, q1 / q8 variants (Phase 2)
                kmeans.cu      k-means update: atomicAdd sums + counts, divide (Phase 3)
                ivf_build.cu   list counts, single-block prefix sum, scatter into lists (Phase 3)
                ivf_scan.cu    naive IVF scan: one block per (query, probed list) (Phase 3; timing option Phase 4)
                ivf_scan_chunked.cu  work items (count, scan, fill) + chunked scan (Phase 4)
                adaptive_policy.cu   fused per-query budget: features + tree walk + cost rule (Contribution C)
                tree_predict.cu      gradient-boosted trees, one thread per row (Contribution C)
  instrument/   timeline.py: SM timeline records -> table, lanes, summary, Gantt chart (Phase 4)
  engine/       cuda_loader.py  loads kernels, template instantiation, smoke test
                ops.py          Python launchers for every kernel
                brute.py        CudaBruteForce: two-step exact search (tiled or cuBLAS distances)
                fused.py        CudaFusedBruteForce + fused_search (Phase 2)
                graphs.py       GraphedSearch: whole search captured as one CUDA Graph (Phase 5)
                kmeans.py       train_kmeans: GPU Lloyd iterations, empty-cluster re-seeding (Phase 3)
                ivf.py          CudaIVF: build (k-means, assign, scan, scatter) and search (Phase 3)
                adaptive.py     AdaptiveIVF: two-round search with a per-query list budget (Contribution C)
  baselines/    numpy_bf.py (CPU), torch_bf.py (GPU), faiss_bf.py (Flat + IVF, CPU + GPU)
  bench/        paths, datasets, ground_truth, timer, run_bench, plots, plot_style,
                adaptive_common / adaptive_train / adaptive_sim (Contribution C)
  rag/          build_corpus, embed, generate, pipeline, queries (SQuAD question set)
  app/          dashboard.py (layout), theme, charts (Plotly), diagrams (SVG), results (saved CSVs),
                live.py (LiveLab on the GPU + offline Replay), snapshot.py (records results/demo/)
  tests/        test_phase0_cpu.py (runs anywhere), test_phase0_gpu.py (Kaggle)
  notebooks/    kaggle_runner.ipynb, kaggle_full_run.ipynb, kaggle_dashboard_offline.ipynb (CPU only)
  results/      CSVs and figures, one folder per dataset
```

## Running on Kaggle

1. New notebook → *Settings → Accelerator → **GPU T4 x2***, *Internet → On*.
2. Get the code in: push this folder to GitHub, or upload it zipped as a private Kaggle Dataset and attach it.
3. Import `notebooks/kaggle_runner.ipynb` (*File → Import Notebook*) and run it top to bottom. To run it unattended in the background, use *Save Version → Save & Run All*.

Commands the notebook runs, from inside `warprag/`:

```bash
pip install -q faiss-gpu-cu12 sentence-transformers "gradio>=6.0" plotly h5py pymupdf google-genai
```

Kaggle already ships CuPy (`cupy-cuda13x`). Don't also install `cupy-cuda12x`: having two CuPy packages installed side by side triggers a warning and can break imports.

```bash
python -m engine.cuda_loader
```

```bash
python -m pytest tests -q
```

```bash
python -m bench.run_bench --dataset sift1m --sections baselines --quick
```

```bash
python -m bench.plots --dataset sift1m
```

```bash
python -m rag.build_corpus --max-passages 100000 && python -m rag.embed
```

```bash
python -m rag.pipeline "What causes the seasons on Earth?"
```

```bash
python -m app.dashboard --share
```

Data is cached in `/kaggle/working/data` (override with `WARPRAG_DATA`), results go to `results/<dataset>/` (override with `WARPRAG_RESULTS`).

## Phase 0 checklist (from the build plan)

| Done when | How to check |
|---|---|
| Template kernels work through CuPy `name_expressions` | `python -m engine.cuda_loader` prints `Smoke test passed` |
| FAISS-GPU Flat recall@10 ≥ 0.999 on SIFT1M | `run_bench` prints `[PASS] FAISS-GPU Flat recall@10 = ...` |
| Baseline numbers saved | `results/sift1m/baselines.csv`, `build_baselines.csv` |
| First plot from the benchmark CSV | `results/sift1m/fig_qps_vs_batch.png`, `fig_recall_qps.png` |
| RAG app answers a question end to end | `python -m rag.pipeline "..."` or the dashboard's Ask WarpRAG tab |

## Phase 1 checklist

| Done when | How to check |
|---|---|
| Warp-select top-K matches NumPy for K = 1, 10, 16, 32, 64, any row length, with splits and ties | `pytest tests/test_topk.py` |
| Top-K queues stay in registers (no spills for K ≤ 32) | `test_topk_queue_stays_in_registers`; `results/<ds>/kernel_resources.csv` (`local_size_bytes` = 0) |
| Recall@10 ≥ 0.999 on SIFT1M | `test_sift1m_recall`; `run_bench --sections brute` prints `[PASS] warprag-twostep ...` |
| Single-query time compared with the memory-bound estimate (512 MB ÷ 320 GB/s ≈ 1.6 ms) | `run_bench --sections brute` prints both, plus achieved GB/s |
| RAG app runs on our own CUDA brute force | `python -m rag.pipeline "..." --engine warprag-twostep` (now the default engine) |

```bash
python -m pytest tests/test_topk.py tests/test_brute.py -q -p no:warnings
```

```bash
python -m bench.run_bench --dataset sift1m --sections brute --quick && python -m bench.plots --dataset sift1m
```

**How the two-step engine works.** Step 1, the distance kernel, writes `‖x‖² − 2q·x` for one chunk of the database. Step 2, the top-k kernel, reads that chunk back and keeps the best K per query. The chunk size comes from `mem_budget_gb` (default 1 GB), so 4,096 queries × 1M vectors never needs a 16 GB buffer.

When there are few queries, each row is also split across many warps, so a single query still keeps all 40 SMs busy. Each chunk or split produces a partial top-K list, and `merge.cu` reduces those lists per query. The `‖q‖²` term is added back at the end, so the returned distances are true squared L2.

## Phase 2 checklist (Contribution A)

| Done when | How to check |
|---|---|
| Fused kernel recall@10 ≥ 0.999 | `pytest tests/test_fused.py`; `run_bench --sections fused` prints `[PASS] warprag-fused ...` |
| Speedup vs batch size chart | `results/<ds>/fig_fused_speedup.png` (fused vs both two-step variants, same run) |
| Roofline chart | `results/<ds>/fig_roofline.png`, numbers in `roofline.csv` |
| Crossover reported | the speedup chart crosses 1 where two-step / GEMM-style reuse starts to win, if it does |

```bash
python -m pytest tests/test_fused.py -q -p no:warnings
```

```bash
python -m bench.run_bench --dataset sift1m --sections fused --batches 1,4,16,64,256,1024,4096 --repeat 3 && python -m bench.plots --dataset sift1m
```

**The kernel.** `fused_topk.cu` computes distances one tile at a time and pushes each distance straight into the register top-K queues. The (batch × database) distance matrix is never written. There are two variants, and the engine chooses by batch size:

- **`q1`** (fewer than 8 queries): one query per block. The 8 warps each scan their own 32-vector tiles (`warp_scan_rows` in `common.cuh`), then the block merges their results.
- **`q8`** (8 or more queries): 8 queries per block. Each database tile is staged once in shared memory and reused by all 8 warps (queries).

**Tuning** (`run_bench --sections fused_tune`). Two settings in `engine/ops.py` were chosen by measurement on the T4. Both measurements contradicted the first guess:

- **`FUSED_SMALL_BATCH = 4`** (`fused_variants.csv`): `q1` wins at 1–3 queries (402 / 601 / 618 q/s vs 200 / 373 / 533 for `q8`), and `q8` wins from 4 queries (738 vs 684, and 1,494 vs 724 at 8).
  - **Expected:** `q1` reads the database once per query, so `q8` should win from 2 queries.
  - **Why it doesn't:** blocks of different queries for the same segment run side by side, so the repeated reads mostly hit L2.
  - **Why `q8` is slow at tiny batches:** most of its 8 warps sit idle, and it waits on two `__syncthreads` per 64-dim chunk. That makes it latency-bound, not bandwidth-bound (200 q/s at batch 1).
- **`MIN_SEG = 4096`** (`fused_small_db.csv`): on a 100k × 384 database at batch 1, 25 segments took 0.89 ms, 98 took 0.97 ms and 320 took 1.15 ms.
  - **Expected:** more blocks would fill the 40 SMs better.
  - **Why it doesn't:** at sub-millisecond kernel times, the extra block-merge and final-merge work costs more than the added parallelism.

**The model** (`bench/roofline.py`). Per call with B queries:

| | Formula | Notes |
|---|---|---|
| FLOPs | 2·B·N·d | |
| Fused traffic | ≈ database + norms + queries + results | arithmetic intensity ≈ B/2 FLOP/byte |
| Two-step traffic | fused traffic + 2·4·B·N bytes | writing then re-reading the distance matrix; intensity capped near d/4 = 32 for SIFT |

The T4's ridge point is ≈ 25 FLOP/byte. This is a compulsory-traffic model, not a hardware-counter measurement; Kaggle doesn't expose counters.

## Phase 3 checklist

| Done when | How to check |
|---|---|
| IVF builds on the GPU | `pytest tests/test_ivf.py` (prefix sum, k-means update, layout: every vector exactly once and in its nearest centroid's list) |
| IVF reaches recall@10 ≥ 0.95 at some nprobe | `test_sift1m_ivf_recall`; `run_bench --sections ivf` prints `[PASS] first warprag-ivf point with recall@10 >= 0.95 ...` |
| Recall vs QPS curve next to FAISS IVF (same nlist) | `results/<ds>/fig_recall_qps.png` (`ivf_sweep.csv`) |
| Cluster-size histogram | `results/<ds>/fig_cluster_sizes.png` (`cluster_sizes.csv`) |
| Build time vs FAISS | `results/<ds>/build_ivf.csv` |

```bash
python -m pytest tests/test_ivf.py -q -p no:warnings -rP
```

```bash
python -m bench.run_bench --dataset sift1m --sections ivf --repeat 3 && python -m bench.plots --dataset sift1m
```

```bash
python -m rag.pipeline "What causes the seasons on Earth?" --engine warprag-ivf --nprobe 4 --no-llm
```

**How the IVF index works.**

*Build:*
1. **k-means** on a 200k-vector sample, 20 iterations with a fixed seed (`kmeans.py`). The assignment step is the fused kernel with K = 1; the update step uses `atomicAdd`. A cluster left empty is re-seeded by splitting the largest one. `atomicAdd` makes the order of floating-point additions vary between runs, so centroids can differ slightly in the last bits even with the same seed.
2. **Assign** every database vector to its nearest centroid.
3. **Count** the vectors in each list.
4. **Prefix sum** of the counts gives each list's start offset. This is the hand-written single-block scan kernel.
5. **Scatter** every vector into its list, so each list is one contiguous block of memory. `ids` records each vector's original id.

*Search:*
1. **Coarse search:** the fused kernel with K = nprobe finds each query's nearest centroids.
2. **List scan:** one thread block per (query, probed list) pair, using the warp tile scanner from Phase 2.
3. **Merge** each query's partial top-K lists into its final top-K.

`search(..., profile=True)` times each search stage with CUDA events.

The naive scan has two weaknesses, measured here and fixed in Phase 4:
- A block's work is the length of its list, and k-means lists are very uneven.
- At batch 1 with nprobe 16 there are only 16 blocks for 40 SMs.

## Phase 4 checklist (Contribution B)

| Done when | How to check |
|---|---|
| Chunked scan gives the same results as the naive one | `pytest tests/test_chunked.py` |
| Throughput and p99 latency for both scans | `fig_balance_qps.png`, `fig_balance_p99.png` (`balance.csv`) |
| SM timeline for both scans | `fig_timeline_kmeans.png`, `fig_timeline_skewed.png` (`timeline_*.csv`) |
| Timeline validated | `timeline_validation.csv`: the timeline's span should be close to the measured kernel time, and the instrumentation overhead is reported |
| Chunk-size sweep and skewed clustering | `fig_chunk_sweep.png`, `fig_cluster_sizes.png` |
| When chunking helps and when it doesn't | written up from the numbers above |

```bash
python -m pytest tests/test_chunked.py tests/test_timeline_cpu.py -q -p no:warnings
```

```bash
python -m bench.run_bench --dataset sift1m --sections balance --repeat 3 && python -m bench.plots --dataset sift1m
```

**The chunked scan.** Every probed list is cut into work items of `chunk` vectors (default 512), with one block per item. Each block then has at most `chunk` vectors to scan, however uneven the lists are. A single query probing 16 lists also produces many blocks instead of 16.

The work list is built on the GPU in three steps:
1. `count_chunks` counts the chunks in each (query, probe) pair.
2. The Phase 3 prefix-sum kernel gives each pair's item offset.
3. `fill_work_items` writes the items.

A query's items are contiguous, so `merge_partials` reduces them with an offsets array. The costs are more partial lists to merge, and one host read of the total item count. That host read is why the chunked mode can't be captured in a CUDA Graph as-is.

**The SM timeline.** With `search(..., instrument=True)`, thread 0 of every scan block records `[SM id, start ns, end ns, vectors scanned]` using `%smid` and `%globaltimer` (`kernels/common.cuh`). `instrument/timeline.py`:
- puts overlapping blocks on the same SM into separate lanes, since an SM runs several blocks at once
- computes the span, how busy the SMs were, the straggler tail (time after 90% of blocks finished) and the work per block
- draws one Gantt row per SM

It shows scheduling and work distribution. It does not show occupancy or memory throughput.

**The skewed index.** Its centroids are random database vectors with no k-means iterations, so dense regions get many lists and some lists grow much longer than others. This makes the imbalance easy to see, next to the normal index where it is mild.

## Phase 5: full evaluation

One command produces everything the report needs:

```bash
python -m bench.run_bench --dataset sift1m --sections all && python -m bench.plots --dataset sift1m
```

`all` runs these sections:

| Section | What it measures |
|---|---|
| `baselines` | NumPy, PyTorch and FAISS Flat / IVF on CPU and GPU |
| `fused` | fused vs both two-step variants; roofline |
| `ivf` | nprobe sweep vs FAISS IVF |
| `balance` | naive vs chunked scan, p50/p99, chunk sweep, SM timelines |
| `latency` | single-query p50/p99 for every GPU method, plus CUDA Graph replay |
| `transfer` | host↔GPU copy time per batch, reported apart from kernel time |
| `scale` | 1M / 5M / 10M synthetic vectors; checks free GPU memory before each size |

If a section crashes, it is logged and skipped. `results/<ds>/meta.json` records each section's status and run time.

On Kaggle, run it in the background:
1. Import `notebooks/kaggle_full_run.ipynb` into a new notebook.
2. Choose *Save Version → Save & Run All*. It takes about 1 hour of GPU time.
3. Download `warprag_results.zip` from the version's *Output* tab.
4. Put the results in the repo:

```bash
cd /Users/mddanishzb/pagp-el/warprag && unzip -o ~/Downloads/warprag_results.zip -d . && git add results && git commit -m "Results: full SIFT1M evaluation on Kaggle T4" && git push
```

| Figure / table | Content |
|---|---|
| `fig_recall_qps.png` | 1. recall@10 vs QPS, all methods (main result) |
| `fig_qps_vs_batch.png` | 2. exact-search QPS vs batch size |
| `fig_roofline.png`, `fig_fused_speedup.png` | 3. Contribution A |
| `fig_cluster_sizes.png`, `fig_balance_*.png`, `fig_timeline_*.png`, `fig_chunk_sweep.png` | 4. Contribution B |
| `fig_scale.png` | 5. latency vs database size |
| `table_build_memory.md` | 6. build time and memory |
| `fig_latency.png` | single-query p50/p99, with and without CUDA Graphs |

**CUDA Graphs** (`engine/graphs.py`). A search is several small kernel launches with Python in between. A graph records them once, and each later search is a single launch.
- **What it removes:** launch cost and the Python overhead between launches.
- **What it doesn't remove:** kernel run time.
- **Which engines can be captured:** the fused brute force and the naive IVF. The chunked IVF can't, because it reads its work-item count on the host, and capture fails with an error, as `test_graphs.py` checks.
- **Memory safety:** memory allocated during capture comes from a private pool, so buffers the graph writes on replay are never handed to anything else.

## Phase 6: WarpRAG Performance Lab

A Gradio + Plotly dashboard that tells the project's story in presentation order. Every headline number is
computed from the CSVs, so a re-run updates the whole dashboard.

| Tab | What it shows |
|---|---|
| Ask WarpRAG | a question answered from Wikipedia, **streamed stage by stage** (embed → GPU search → answer written word by word) with real timings and a time-split bar (Amdahl); numbered, cited sources; per passage: also in exact search?, which IVF group; engine toggle (incl. adaptive IVF); every engine on the same question |
| Try adaptive search | any question through adaptive IVF, live, as a **slow-motion replay of the GPU's decision** (round 1, predicted neighbours per group, the cost rule's budget, round 2, the truth from exact search, the oracle, vectors saved) next to a **semantic map** of the IVF groups where the question lands; check that the replay matches the GPU kernel's decision; λ slider |
| Your documents | a preloaded book library (`python -m rag.library build`) or a live upload (PDF/TXT/MD), searched exactly on the GPU; answers cite book and page |
| Benchmark race | CPU vs PyTorch vs FAISS vs our kernels on the RAG corpus, **animated bars** arriving as each engine finishes, winner crowned; the full SIFT1M charts below |
| Inside the GPU | **playback of the real per-block SM clocks** of the naive and chunked scans (40 lanes, finish lines, idle tail, scrub bar); saved SIFT1M or live on the corpus |
| Adaptive IVF | Contribution C: equal-recall cards and table, a λ knob over the recall/throughput curve, lists per question, time per stage, round-2 SM playback; Wikipedia corpus or SIFT1M |
| Many users (router) | 1–4,096 simulated users (SQuAD test questions) as one GPU batch, **animated**: users reach the router gate, which flips to its engine, wait in the GPU for the measured batch time, and leave answered; both engines' times race; the router picks from a measured sweep (`python -m bench.router_sweep`) |

**Answer writer.** The search is the project; a language model only writes the answer from the passages.
- `--llm auto` (default): **Gemini through the Gemini API** when `GEMINI_API_KEY` is set (on Kaggle: *Add-ons →
  Secrets*, then the notebook's key cell), otherwise **Qwen2.5-0.5B** locally on the GPU.
- The main model is **Gemini Flash**, through Google's `gemini-flash-latest` alias, which Google keeps on the
  newest Flash model (override with `--llm-model` or `WARPRAG_GEMINI_MODEL`). If the alias is unavailable to
  your key, it switches once to the newest Flash model the API lists. It runs on Google's servers, so the T4 stays free for search; questions and
  retrieved passages are sent to Google.
- Answers are written outside the GPU lock, so a slow API call never blocks another user's search. If the API
  fails, the page says so and still shows the passages; `--llm-backup` also loads the local model as a backup.

**Animations.** `app/widgets.py` + `app/static/warprag.js`: Gradio 6 HTML components that replay the JSON
each handler returns on a canvas (no CDN, works offline). Every animation replays real data from the GPU
call that just ran and is labelled as a slow-motion replay where the real event is faster than the eye.

**Modes.**
- **Live** (`python -m app.dashboard --share`, Kaggle T4): everything runs on the GPU. Add `--no-llm` if memory is tight.
  It first **warms up** (`app/warmup.py`: builds every index, compiles the kernels, loads the models, runs the
  explorer and router once) and prints a system check; the same checklist is in the dashboard's *System check*
  panel, with a Re-check button. `--no-warmup` skips it.
- **Offline** (`python -m app.dashboard --offline`): no GPU. It reads the saved results and replays `results/demo/`
  (recorded questions only; Your documents needs the GPU). Live mode also falls back to offline if the GPU or the
  corpus is missing. Every live tab shows a message instead of crashing if a GPU call fails mid-demo.

**On Kaggle (T4, interactive session).** Run the notebook's last section, *Live demo (presentation day)*, after
the setup, RAG corpus and C3 cells:
1. *(optional)* `python -m rag.library build --name library <books>` for the Your documents tab.
2. `python -m bench.router_sweep` (~1 min) for the Many users tab.
3. `python -m app.snapshot` (~5 min): answers and inspection for the Ask tab, the explorer at several λ values,
   both races, live SM timelines.
4. The live dashboard (warm-up, then the link).

Download `results/demo/` and `results/rag/router_sweep.csv` and commit them, so the offline backup works anywhere.

**Backup on presentation day.** `notebooks/kaggle_dashboard_offline.ipynb` runs offline mode on a CPU session
(no GPU quota). Locally:

```bash
pip install gradio plotly && python -m app.dashboard --offline
```

Tests (no GPU; with pytest, or as a plain script):

```bash
python tests/test_dashboard_cpu.py
```

## Contribution C: learned, query-adaptive IVF

Normal IVF scans the same `nprobe` lists for every query. Here a gradient-boosted model, evaluated inside a
CUDA kernel, predicts how many true neighbours each further list holds. Every query then scans only the lists
worth their cost (`predicted neighbours − λ × vectors`). The two-round search reuses the fused coarse
search (A) and the chunked scan (B): skipped lists are −1 in the probe matrix, so the scan kernels did not
change. Details, related work and all numbers: [docs/contribution_c.md](docs/contribution_c.md).

| Batch 4096, equal recall | Learned vs normal IVF | Vectors scanned | vs FAISS IVF |
|---|---|---|---|
| Wikipedia corpus, recall 0.956 | **1.50×** (11,157 vs 7,424 q/s) | −30% | 1.53× |
| SIFT1M, recall 0.952 | **1.22×** (22,855 vs 18,726 q/s) | −22% | 1.07× |

**Limits:**
- The model costs 0.7–1.0 ms per call. At batch 1 and batch 16, normal IVF stays faster.
- Above about 0.97 recall on the corpus, FAISS is faster.
- Chunking evens out round-2 blocks (2.2× → 1.2× the average work) but does not make round 2 faster.

```bash
python3 bench/adaptive_sim.py            # CPU go/no-go simulation on SIFT1M (Mac)
python3 tests/test_adaptive_cpu.py       # CPU tests
# Kaggle T4: tests/test_adaptive.py, then
python -m bench.run_bench --dataset sift1m --sections adaptive
python -m rag.queries && python -m bench.run_bench --dataset rag --nlist 256 --chunk 128 --sections ivf,adaptive --no-cpu
python -m rag.pipeline "What causes the seasons on Earth?" --engine warprag-ivf-adaptive
```

| Figure (`results/sift1m/`, `results/rag/`) | Content |
|---|---|
| `fig_adaptive_recall_qps.png`, `fig_adaptive_recall_qps_b16.png` | recall vs throughput: fixed nprobe, ratio rule, learned, FAISS (batch 4096 / 16) |
| `fig_adaptive_recall_cost.png` | recall vs vectors scanned per query |
| `fig_adaptive_lists.png` | lists per query chosen by the model vs the one fixed nprobe |
| `fig_timeline_adaptive.png` | round-2 SM timeline, naive vs chunked |
| `fig_adaptive_sim.png` (SIFT1M only) | the CPU simulation, including the oracle |

## Benchmark protocol

- GPU methods get queries that are already on the GPU, so host↔GPU copies are not in the timings. The `includes_transfer` column flags any exception, such as FAISS without `torch_utils`.
- Each measurement does warm-up runs first, then takes the median of `--repeat` runs. `total_ms_std` records the spread.
- Throughput is measured on the first 4,096 queries (1,024 with `--quick`), processed in batches of 1, 16, 256 and 4,096.
- CPU baselines run on a 100-query subset. Their rows are labelled `device=cpu`.
- All methods use FP32, the same `nlist` (1,024) and the same `nprobe` values.

## Running the CPU tests locally (no GPU)

```bash
python -m pytest tests/test_phase0_cpu.py -q
```

## Troubleshooting

- **`faiss_status()` shows `gpus: 0` or the import fails:** check that `faiss-gpu-cu12` matches the notebook's CUDA 12 runtime. If NumPy 2 is the conflict, try `pip install "faiss-gpu-cu12" "numpy<2"` and restart the session. As a last resort, use FAISS-CPU plus the PyTorch GPU baseline, as the build plan's risk table suggests.
- **The SIFT1M download fails** (the FTP site is sometimes blocked): attach any Kaggle dataset that contains `sift_base.fvecs`, `sift_query.fvecs` and `sift_groundtruth.ivecs`. `bench/datasets.py` searches `/kaggle/input` for them.
- **The GPU runs out of memory with the LLM loaded:** run benchmarks and the dashboard in separate sessions, or start the dashboard with `--no-llm`.
