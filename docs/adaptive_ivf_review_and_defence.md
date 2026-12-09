# Adaptive IVF (Contribution C): literature review, implementation, results and how to defend it

This document is the presentation companion to [contribution_c.md](contribution_c.md). It covers:

- what has been published on query-adaptive vector search;
- where the gaps are, and which of them WarpRAG fills;
- exactly what was built and measured;
- how to present it and answer critical questions.

All numbers are from a Tesla T4 on Kaggle. They are read from `results/rag/` and `results/sift1m/` and match
the dashboard's **Adaptive IVF** tab.

Papers whose details are not yet verified against the paper itself are marked †. Check them before quoting
them in the final report.

---

## Contents

1. [Background in five minutes](#1-background-in-five-minutes)
2. [Literature review](#2-literature-review)
3. [Research gaps](#3-research-gaps)
4. [What we built](#4-what-we-built)
5. [Results](#5-results)
6. [Honest negatives (say them before you are asked)](#6-honest-negatives)
7. [How to present it](#7-how-to-present-it)
8. [Cross-questions and how to answer them](#8-cross-questions-and-how-to-answer-them)
9. [Numbers cheat sheet](#9-numbers-cheat-sheet)
10. [References (IEEE style)](#10-references-ieee-style)

---

## 1. Background in five minutes

- **Vector search.** A question is turned into a vector of 384 numbers (an *embedding*). The search finds
  the stored passages whose vectors are closest.
  - **Exact (brute-force) search** compares the question with every passage.
  - **Approximate search** compares with only some passages and accepts missing a few true neighbours.
- **IVF (inverted file index).**
  - **Build:** k-means groups the database into `nlist` clusters, called *lists*. Each list has a centre,
    its *centroid*.
  - **Search, step 1:** find the `nprobe` centroids nearest the question.
  - **Search, step 2:** scan only those lists.
- **recall@10** is the fraction of the true 10 nearest neighbours that the search returns. 0.95 means 9.5 of
  10 on average.
- **The knob.** A larger `nprobe` means higher recall but more vectors scanned, so it is slower.
- **The problem this contribution attacks.** Every IVF system (FAISS, cuVS, Milvus, our Phase 3–4 engine)
  uses **one `nprobe` for every query**.
  - Easy questions find all 10 neighbours in the first 2–3 lists. Hard questions, near cluster boundaries,
    need 40+.
  - To reach a target recall *on average*, `nprobe` is set high enough for the hard ones, so the easy ones
    overpay.
  - On our Wikipedia corpus at recall 0.956, normal IVF scans about **35 lists for every question**. The
    learned policy scans:

    | Share of questions | Lists scanned |
    |---|---|
    | A quarter | 13 or fewer |
    | Half | 19 or fewer |
    | A quarter | 32 or more |
    | 10% | 51 or more, up to all 64 candidates |

---

## 2. Literature review

The review is organised by idea rather than by date. Section 2.8 then puts every paper in one comparison
table.

### 2.1 Foundations: IVF and GPU search

- **Inverted files.** Sivic and Zisserman [1] borrowed the inverted file from text retrieval for visual
  search.
- **IVF with compression (IVFADC).** Jégou, Douze and Schmid [2] combined a coarse k-means quantizer
  (IVF) with product quantization. This is the design all current IVF libraries descend from. `nprobe` is a
  global parameter there and in every follow-up.
- **IVF on the GPU (FAISS).** Johnson, Douze and Jégou [3] built FAISS-GPU:
  - IVF list scanning with a fast *k*-selection on the GPU;
  - batched queries;
  - billion-scale results.
  This is the baseline we compare against. Its per-query work is uniform by design: every query in a batch
  scans the same `nprobe` lists.
- **Graph search on the GPU (CAGRA).** CAGRA [4] is a GPU graph index (NVIDIA cuVS). It shows GPUs are the
  default for high-throughput ANN, but it is graph-based and has no per-query adaptivity either.
- **Why it matters for RAG.** Lewis et al. [5] introduced retrieval-augmented generation (RAG). Retrieval
  quality (recall) directly limits answer quality, which is why we compare at *equal recall*.

### 2.2 Learned adaptive early termination (the starting point)

**Li, Zhang, Andersen and He, SIGMOD 2020 [6], "Improving ANN search through learned adaptive early
termination".**
- **Observation.** A fixed search depth wastes work, because the depth needed per query varies widely and
  most queries need far less than the worst.
- **Method.**
  - Gradient-boosted decision trees (GBDT) predict, per query, the termination condition: how many lists
    (IVF) or graph steps (HNSW) to search.
  - Features include the query and intermediate results, such as the distance to the current k-th neighbour
    after a short initial search.
  - Built into FAISS.
- **Result.** Large latency reductions at the same recall on CPU, for IVF and HNSW.
- **Limits.**
  - CPU only, one query at a time.
  - The model predicts a single stopping point that must reach *all* the neighbours needed for the target,
    so a single hard neighbour forces a long search.
  - No notion of a GPU batch.

**Our relation.** Same family: GBDT, features from a short first round. We use a different prediction target
(Section 4.3) and run on the GPU.

### 2.3 Declarative recall: DARTH

**Chatzakis, Papakonstantinou and Palpanas, DARTH, PACMMOD / SIGMOD 2026 [7].**
- **Idea.** The user declares a target recall instead of tuning `nprobe` or `efSearch`.
  - A recall predictor (GBDT) is called **at intervals during the search**.
  - The search stops once the predicted recall reaches the target.
- **Scope.** Mainly HNSW. The authors show it carries over to IVF, reporting large speed-ups over search
  without early termination.
- **Limits.**
  - CPU, sequential per query.
  - Calling a predictor repeatedly *during* the search is natural on a CPU but would stall a GPU batch: every
    check is a synchronisation point.

### 2.4 Predicting per-query recall curves: PCE-Net and QASP

- **PCE-Net†.** Learns a single `nprobe` per query; cited by QASP as its learned baseline. We have only
  QASP's description of it, so cite it through QASP or read it first.
- **QASP, Ferhatosmanoglu, Kumar, Wagner and Warfield (Amazon), IEEE ICDE 2027 (to appear) [8].**
  - **Method.**
    - A supervised regressor predicts, up front, **each query's whole recall-versus-partitions curve**: how
      much each further partition adds.
    - The per-query `nprobe` for any target is read off that curve.
    - A reactive step compares the predicted and observed discovery rates of new neighbours during the
      search and adjusts the depth.
  - **Argument against PCE-Net.** Predicting one `nprobe` ties the model to one recall target and gives
    higher variance and more data read. Predicting per-partition contributions is more robust.
  - **Hardware.** All experiments run on a 96-core Intel Xeon. A GPU is mentioned only as a way to speed up
    batched model inference.
  - **Relation to us.** QASP is the **closest work**.
    - **Shared:** both predict *per-partition contribution*, not a single `nprobe`. This independently
      supports our design choice; our CPU simulation reached the same conclusion (Section 5.1).
    - **Different:** our decision runs inside a fused CUDA kernel, and the variable work is executed in a
      GPU batch.

### 2.5 Adaptive partition scanning in full systems: Quake, HAKES, Lance

- **Quake, Mohoney et al.†, USENIX OSDI 2025 [9].** An adaptive *partitioned* (IVF-style) index.
  - It keeps partitions healthy as data and queries change, splitting and merging them with a cost model.
  - **APS (adaptive partition scanning)** chooses per query how many partitions to scan to meet a recall
    target, by estimating how likely each partition is to hold a true neighbour.
  - Reported to match a tuned "oracle" `nprobe` without per-workload tuning. Uses parallel scanning aware of
    NUMA memory layout.
  - **Hardware:** CPU.
  - **Limit for us:** its focus is dynamic data, and APS is a geometric estimate, not a learned model. There
    is no GPU execution.
- **HAKES, Hu et al. (NUS), 2025 [10] (arXiv; VLDB 2025 version†).** A distributed vector database.
  - Two-stage filter-then-refine search over IVF, with learned lightweight compression for the filter stage.
  - **Early termination** based on intermediate results, controlled by two parameters.
  - Separate filter and refine workers, so it scales under concurrent reads and writes.
  - **Limit:** the termination rule is a tuned heuristic. CPU and distributed.
- **Lance (open-source columnar format), PR #10443 [11].** Adds adaptive `nprobe` to *batched* IVF search,
  sharing partition loads across queries while applying per-query stopping rules.
  - It is not a paper, but it shows the industry problem we target: adaptive budgets **inside a batch**.

### 2.6 Exact and geometric pruning: CLIP, the triangle inequality, SieveIVF

- **Triangle-inequality pruning.** Skip list `j` if `‖q − c_j‖ − radius_j` exceeds the current k-th
  distance.
  - It is exact, but in high dimensions distances concentrate, so the bound rarely fires.
  - A public benchmark (qann issue #86 [12]) found it still scanned **62–100%** of lists on SIFT.
- **CLIP, 2026 [13].** A cosine-law lower bound that prunes lists *within* `nprobe`.
  - QPS gains of 5.8–46.7%.
  - CPU; batching is not discussed.
- **SieveIVF, 2026 [14].** Per-query stopping inside batched, partition-major IVF execution, aimed at
  training-data de-duplication with a distance threshold.
  - Not GPU-specific.
- **Our relation.** These motivated using a **learned** predictor instead of a bound. We keep geometric
  information (list radius, sub-centroids) as *features* rather than as a hard rule.

### 2.7 Guarantees and other recent work (2026)

- **CaST, Zhang et al., arXiv Nov 2026 [15].** Early termination calibrated with binomial tests, so the
  answer is exact with probability ≥ 1 − ε, with a bound on the cost gap to the best rule.
  - Graph indexes (HNSW, Vamana), CPU.
  - It is not IVF, but shows the field moving towards *guarantees*.
- **PQR-Search, Loh and Lee, arXiv Nov 2026, submitted to ICDE 2027 [16].** A per-query recall guarantee,
  Pr[recall < τ] ≤ δ.
  - Uses a random rotation and 1-bit codes of IVF residuals.
  - It screens **every** list instead of choosing how many to scan, so the cost still grows with the data.
  - Appears to be CPU (AVX-512).
- **InSituANN, Xu et al. (PKU), arXiv Aug 2026 [17].**
  - GPU does the coarse routing and PQ pruning; CPU does the exact scan over host-resident lists.
  - Uses one global `nprobe` (sweeps 1–512), so it is **not** adaptive.

### 2.8 Comparison table

| Work | Year, venue | Per-query adaptive? | How it decides | Learned? | Hardware | Batch-aware? |
|---|---|---|---|---|---|---|
| FAISS-GPU [3] | 2021, IEEE TBD | No (fixed `nprobe`) | — | — | **GPU** | Yes, uniform work |
| Li et al. [6] | 2020, SIGMOD | Yes | Predicts stop point | GBDT | CPU | No |
| DARTH [7] | 2025/26, PACMMOD | Yes | Recall predictor during search | GBDT | CPU | No |
| QASP [8] | 2027, IEEE ICDE | Yes | Predicts recall curve per partition, plus reactive correction | Regression | CPU | No |
| Quake (APS) [9] | 2025, OSDI | Yes | Geometric recall estimate | No | CPU | No |
| HAKES [10] | 2025 | Partly | Intermediate-result heuristic | Compression only | CPU, distributed | No |
| CLIP [13] | 2026, arXiv | Prunes within `nprobe` | Cosine-law bound | No | CPU | Not discussed |
| SieveIVF [14] | 2026, arXiv | Yes (threshold) | Per-query stop | No | Not GPU-specific | Yes |
| PQR-Search [16] | 2026, arXiv | Guarantee, scans all | 1-bit screening | No | CPU | No |
| InSituANN [17] | 2026, arXiv | No | Global sweep | — | GPU + CPU | Yes |
| **WarpRAG C (ours)** | 2026, course project | **Yes** | **Predicted neighbours per list − λ × cost** | **GBDT in a CUDA kernel** | **GPU** | **Yes: masked chunked work lists** |

---

## 3. Research gaps

| # | Gap in the literature | Evidence | Addressed by WarpRAG? |
|---|---|---|---|
| **G1** | **Adaptive probing has only been shown on CPUs.** GPU IVF (FAISS, cuVS, InSituANN) uses one `nprobe` per batch. | Section 2.8: every adaptive method is CPU; QASP uses a GPU only for model inference | **Yes:** the whole decision and the variable-work search run on the GPU |
| **G2** | **Variable per-query work inside a GPU batch is unstudied.** On a GPU, uneven work could create stragglers that waste the saving. | No adaptive paper measures SM utilisation | **Yes, measured:** masked work lists plus SM timelines. The answer is negative, and that is a finding: the hardware scheduler already balances it (Section 6) |
| **G3** | **Model overhead on the GPU critical path.** CPU methods call the model on the host. On a GPU, a host round-trip or many small kernels would wipe out the gain. | DARTH-style repeated checks need synchronisation points | **Yes:** one fused kernel for features, 150 trees and the budget, with no host round-trip; 3.9 → 0.72 ms (SIFT, batch 1) |
| **G4** | **Predicting one `nprobe` per query is capped.** Every query must find its hardest neighbour. | QASP's argument against PCE-Net; our simulation: 16–22% saving vs 54% for the oracle | **Yes:** a gain model per list plus a one-knob cost rule gave 25–28% in simulation and up to 30% fewer vectors on the GPU |
| **G5** | **Evaluation on real RAG questions.** Most papers use SIFT, GIST or Deep1B with synthetic or held-out base vectors as queries. | — | **Partly:** real SQuAD questions on a Wikipedia corpus, with separate train and test splits |
| G6 | **Latency predictability** under adaptive budgets (fixed `nprobe` makes batch cost predictable). | — | **Not yet.** This is the planned C5 budgeted policy: same total work per batch, allocated by the model |
| G7 | **Guarantees** (per-query recall bounds). | CaST, PQR-Search | **No.** We report mean recall and per-query distributions, not guarantees |
| G8 | **Small-batch / single-query efficiency** of learned policies on a GPU. | Overhead dominates at batch 1 | **No, and we show it as a limit:** 1.5–1.8 ms vs 0.4–0.7 ms at batch 1 |

**Positioning sentence (use it verbatim):**

> "Adaptive per-query probing is established on CPUs (Li et al., DARTH, QASP, Quake). We found no GPU IVF
> that adapts per query. Our contribution is making the decision *inside* the GPU pipeline and executing
> uneven per-query work in a batch, and measuring honestly where that wins and where it doesn't."

Never claim "first". Say "we found no prior GPU implementation in our search".

---

## 4. What we built

### 4.1 Where it sits in WarpRAG

WarpRAG has three contributions, each built on the previous one:

| Contribution | What it is | Kernel |
|---|---|---|
| **A** | Fused distance + top-k: exact search in one CUDA kernel | `fused.cu` |
| **B** | IVF with **chunked work lists**: long lists are cut into equal chunks so no GPU block gets a huge list | `ivf_scan_chunked` |
| **C** | **Adaptive IVF**: decides per question how many lists to scan (this document) | `adaptive_policy.cu` |

C reuses A (the coarse centroid search) and B (the list scan) unchanged. That reuse is part of the design
argument.

### 4.2 Two-round search (`engine/adaptive.py`)

```
question vectors (batch of nq)
        │
        ▼
 ┌──────────────┐  fused top-64 nearest centroids, KEEP their distances      (Contribution A kernel)
 │ 1. Coarse    │
 └──────┬───────┘
        ▼
 ┌──────────────┐  scan the 2 nearest lists of every question (p1 = 2)        (Contribution B chunked scan)
 │ 2. Round 1   │  → a first top-10 and its k-th distance
 └──────┬───────┘
        ▼
 ┌──────────────┐  one CUDA kernel: 26 features → 150 trees → budget m[q]      (adaptive_policy.cu)
 │ 3. Policy    │
 └──────┬───────┘
        ▼
 ┌──────────────┐  probe matrix (nq × 64), entries outside [2, m[q]) set to −1  (same chunked scan, unchanged)
 │ 4. Round 2   │  → −1 produces zero work, so each question scans only its own budget
 └──────┬───────┘
        ▼
 ┌──────────────┐  merge round-1 and round-2 top-10s                          (merge_uniform)
 │ 5. Merge     │
 └──────────────┘
```

**Key engineering trick: per-query budgets need no change to the scan kernel.**
- The round-2 probe matrix is padded to 64 columns, and every list a question should *not* scan is
  overwritten with −1.
- `make_work_items` turns −1 into zero chunks, so the existing chunked scan does variable work per question
  automatically.
- **Correctness check, as a GPU test:** `Fixed(m)` gives every question `m` lists through the same two
  rounds, and it returns **exactly** the same results as normal IVF at `nprobe = m`.

### 4.3 What the model predicts, and why

**The obvious idea, rejected.**
- The model would predict `nprobe` per question, i.e. "how many lists until all 10 neighbours are found".
  This is the Li et al. / PCE-Net style.
- In our CPU simulation it saved only **16–22%**. A perfect version is still capped, because it must chase
  each question's *farthest* neighbour, which may sit in list 50.

**What we do instead (the gain model).**
- For each question *q* and each candidate list at rank *j* (2 ≤ *j* < 64), the model predicts **how many
  of q's true top-10 neighbours list j holds**.
- **Cost rule:** each question scans the prefix of its ranked lists that maximises

  ```
  predicted neighbours found − λ × vectors scanned
  ```

  - This is a cumulative sum plus an argmax per question: no sort, cheap on a GPU.
  - **λ**, the "price of one vector", is **one global knob**. Sweeping it traces the recall/throughput curve,
    exactly as sweeping `nprobe` does for normal IVF.
- **Why it is better.** The rule may *give up* a far-away neighbour that costs too much, and spend that work
  on another question where it buys more recall. With perfect predictions this rule matches the best
  possible allocation (oracle 10,446 vs 10,174 vectors in simulation).
- **Labels are exact and cheap.** For each training question, take its exact top-10 neighbours, find which
  list each one lives in, and count per list.

### 4.4 Features (26)

| Group | Count | Features | Intuition |
|---|---|---|---|
| Query | 16 | Centroid distances `d_c[1..8]/d_c[0]`; log `d_c[0]`; log round-1 best and k-th distance; k-th distance vs next centroid; best-to-k-th gap; number of centroids closer than the k-th distance; round-1 vectors scanned; ‖q‖ | Is this question near a cluster boundary (hard), or deep inside one cluster (easy)? |
| Query × list | 6 | Rank, log rank; this list's centroid distance relative to `d_c[0]`, to the k-th distance, and to the gap; log list size | How promising is *this* list for *this* question? |
| List | 4 | 90th-percentile radius; nearest of **8 sub-centroids** inside the list, relative to the k-th distance and to `d_c[0]` | A list's centroid can be far while one of its *parts* is close. Sub-centroids (k-means inside each list, computed once at build time) catch that |

Adding the list features was the step that moved the simulation from "not worth it" to **GO**.

### 4.5 Model and training

| Item | Value |
|---|---|
| Model | scikit-learn `HistGradientBoostingRegressor`, 150 trees, ≤ 15 leaves, squared error |
| Training data, Wikipedia corpus | 6,000 SQuAD *train* questions |
| Training data, SIFT1M | 5,904 SIFT queries (4096–9999); never used in any benchmark |
| Test data | 4,096 SQuAD *validation* questions; SIFT queries 0–4095 |
| Ground truth | Exact top-64 from the fused brute-force engine (corpus); SIFT's own ground truth |
| Training time | About 11 s |
| Export | Trees flattened to arrays in `results/<ds>/adaptive_model.json`, evaluated on the GPU |

The train and test question sets are disjoint and come from different SQuAD splits, so there is no
leakage.

### 4.6 The fused policy kernel (`kernels/adaptive_policy.cu`)

One block of 64 threads per question:

1. Stage the question vector and its 64 centroid distances in **shared memory**.
2. **One warp per candidate list** computes the distances to that list's 8 sub-centroids. Lanes stride over
   the dimensions, then a **warp-shuffle reduction** sums them.
3. Thread 0 computes the 16 query features. One thread per list computes its list features.
4. **Each thread walks all 150 trees** for its (question, list) pair. Trees are flat arrays: feature,
   threshold, left, right, value.
5. Thread 0 runs the prefix scan plus argmax and writes `m[q]`.

**Why fuse?** The first version used about 20 separate CuPy kernels, which meant many launches and many
global-memory round-trips. Fusing cut the policy stage:

| Data, batch | Before (CuPy) | After (fused) | Speed-up |
|---|---|---|---|
| SIFT, 1 | 3.9 ms | 0.72 ms | 5.4× |
| SIFT, 4096 | 44.6 ms | 5.3 ms | 8.4× |
| Corpus, 1 | 3.49 ms | 1.02 ms | 3.4× |

**Course concepts used:** shared memory, warp-level primitives (shuffle reduction), one block per work unit,
kernel fusion to cut launch overhead and memory traffic, and the GPU block scheduler.

### 4.7 Policies compared, all through the same two-round code

| Policy | Meaning | Role |
|---|---|---|
| `plain` | Normal chunked IVF at `nprobe = 2…64` | The real baseline |
| `Fixed(m)` | Every question gets `m` lists via two rounds | Correctness check (equals plain) and two-round overhead |
| `RatioRule(τ)` | Keep scanning while the next centroid is within τ × the current k-th distance | **No-ML heuristic**: does learning matter? |
| `Gain(λ)` | Learned model plus cost rule | **Our method** |
| FAISS `faiss-ivf-gpu` | FAISS GPU IVF, same `nlist` | External industry baseline |

### 4.8 Validation

- **CPU tests** (`tests/test_adaptive_cpu.py`, 7/7 pass):
  - label computation on a toy IVF;
  - feature shapes;
  - exported trees equal sklearn `predict`.
- **GPU tests** (`tests/test_adaptive.py`):
  - `Fixed(m)` equals normal IVF exactly;
  - scanning all lists gives exact search;
  - the masked work items cover exactly the selected lists;
  - the fused policy equals the CuPy policy;
  - an empty round 2 still returns the round-1 results.
- **Fair comparison method: equal-recall interpolation.** `nprobe` takes discrete steps, so "fastest
  setting reaching 0.95" can overshoot to 0.97 and look unfairly slow. Instead, the baseline's QPS is
  interpolated (log-linearly between its measured points) at **exactly the recall our method reached**. The
  raw "fastest measured setting" table is also shown in the dashboard. Using it would *inflate* our SIFT
  speed-up to +39%; we report +22%.

---

## 5. Results

### 5.1 Go/no-go simulation (CPU, SIFT1M, before writing any CUDA)

| Policy | Vectors saved vs fixed `nprobe` at recall 0.95 |
|---|---|
| Model predicting `nprobe` per query (first idea) | 16–22% |
| **Gain model + cost rule + list features** | **25–26%** (25–28% at recall 0.98) |
| Oracle (perfect knowledge) | 54% (46% at 0.90, 63% at 0.98) |

- The gain model also scans 32–45% fewer vectors than the no-ML ratio rule.
- **Decision: GO (barely).** The pre-set threshold was ≥ 25%. The gap to the oracle is prediction quality,
  not the rule.
- Story point: *we de-risked the CUDA work with a cheap simulation and set the pass mark in advance.*

### 5.2 Throughput at equal recall, batch 4096 (main result)

**Wikipedia corpus** (100k Simple English Wikipedia passages; MiniLM 384-d, normalised; `nlist` 256; 4,096
SQuAD validation questions):

| Recall (learned) | Learned q/s | Normal IVF q/s | Speed-up | Vectors saved | vs FAISS IVF |
|---|---|---|---|---|---|
| 0.905 | 23,327 | 17,552 | **1.33×** | 30% | 1.71× |
| **0.956** | **11,157** | **7,424** | **1.50×** | **30%** | **1.53×** |
| 0.980 | 4,851 | 4,453 | 1.09× | 10% | 0.78× (FAISS wins) |

**SIFT1M** (1M vectors; 128-d; `nlist` 1024; 4,096 queries):

| Recall (learned) | Learned q/s | Normal IVF q/s | Speed-up | Vectors saved | vs FAISS IVF |
|---|---|---|---|---|---|
| 0.920 | 30,195 | 25,897 | 1.17× | 20% | 0.96× |
| **0.952** | **22,855** | **18,726** | **1.22×** | **22%** | **1.07×** |
| 0.984 | 14,279 | 10,456 | 1.37× | 28% | 1.22× |

**Winning band** (where the learned policy beats both normal IVF and FAISS):

| Dataset | Band (recall) |
|---|---|
| Wikipedia corpus | 0.81–0.97 |
| SIFT1M | 0.95–0.99 |

### 5.3 Does the learning matter? (ratio rule, no ML)

The ratio rule is **slower than plain IVF** except near recall 0.98, where every policy scans almost
everything. At recall ≥ 0.95 on the corpus it reaches 5,596 q/s vs 8,163 for plain IVF. The gain over a
hand-written heuristic comes from the model.

### 5.4 Budgets really vary per question (corpus, recall 0.956)

| | p10 | p25 | Median | p75 | p90 | Mean | Max |
|---|---|---|---|---|---|---|---|
| Lists per question (learned) | 10 | 13 | 19 | 32 | 51 | 24.7 | 64 |
| Normal IVF (every question) | ≈ 35 | ≈ 35 | ≈ 35 | ≈ 35 | ≈ 35 | ≈ 35 | ≈ 35 |

On SIFT1M at recall 0.952: median 16, p90 27, mean 16.7 lists, vs about 21 for normal IVF.

### 5.5 Where the time goes (ms per call)

| Data, batch | Coarse | Round 1 | **Policy (fused)** | Round 2 | Merge |
|---|---|---|---|---|---|
| Corpus, 1 | 0.30 | 0.24 | **1.02** | 0.34 | 0.19 |
| Corpus, 16 | 0.45 | 0.35 | **0.80** | 1.29 | 0.03 |
| Corpus, 4096 | 7.9 | 25.7 | **11.2** | 303 | 0.11 |
| SIFT1M, 1 | 0.25 | 0.24 | **0.72** | 0.28 | 0.32 |
| SIFT1M, 4096 | 5.7 | 20.8 | **5.3** | 147 | 0.06 |

At batch 4096 the policy is about 3% of the call (corpus) and saves far more in round 2. At batch 1 it is the
largest stage.

### 5.6 Round 2 on the GPU (SM timelines, batch 64)

| | Naive scan | Chunked scan |
|---|---|---|
| Biggest block vs average (corpus) | 2.18× | 1.17× |
| Biggest block vs average (SIFT) | 2.15× | 1.23× |
| Round-2 time (corpus) | 4.25 ms | 4.33 ms |
| Round-2 time (SIFT) | 2.44 ms | 2.51 ms |

Chunking evens out the work per block but does **not** make round 2 faster (explained in Section 6).

### 5.7 Where to point in the dashboard

| Result | Where it is |
|---|---|
| Headline cards and equal-recall table | Adaptive IVF tab, top |
| Recall-vs-QPS curve and λ slider | Sub-tab "Speed vs accuracy" |
| Budget histogram (Section 5.4) | Sub-tab "Work per question" |
| Stage times (Section 5.5) | Sub-tab "Where the time goes" |
| SM timeline (Section 5.6) | Sub-tab "Round 2 on the GPU" |
| Small-batch loss | Switch batch to 16 |

---

## 6. Honest negatives

State these yourself. Examiners respect a contribution that knows its limits, and it disarms most critical
questions in advance.

1. **Single questions get slower.**
   - Batch-1 median latency is 1.5–1.8 ms with the learned policy vs 0.4–0.7 ms for normal IVF.
   - **Why:** the model alone costs 0.7–1.0 ms. One question means one block on one of 40 SMs, and each
     thread walks 150 trees. The GPU is mostly idle.
   - **Practical answer:** for one-question-at-a-time chat, use normal IVF (or IVF + CUDA Graph from Phase
     5). Use adaptive IVF for batch retrieval: offline RAG evaluation, bulk indexing, many users served
     together.
2. **Small batches lose too.** At batch 16 the learned policy reaches 0.6–0.9× of normal IVF at equal
   recall, even though it scans 20–30% fewer vectors. The fixed policy cost does not shrink with the batch.
3. **Our straggler hypothesis was wrong.**
   - We expected per-query budgets to create straggler blocks that the chunked scan would fix. Chunking does
     even out block sizes (2.2× → 1.2×), but round 2 is not faster.
   - **Why:** with thousands of small blocks, the hardware block scheduler already keeps 95–99% of SMs busy.
     The imbalance is *between* blocks, which the hardware schedules dynamically, not *inside* one long
     block.
   - This is a finding, not a failure. It tells you when software load balancing is worth it: skewed lists
     (Contribution B), not uneven per-query budgets.
4. **Very high recall.** Above about 0.97 on the corpus, FAISS's IVF scan is faster: almost every question
   needs almost every list, so there is little to save.
5. **One host synchronisation remains.** The round-2 work-item count is read back to the CPU to size the
   launch, so this path cannot yet be captured as a CUDA Graph.
6. **Scale of evaluation.**
   - Two datasets (100k and 1M vectors), one GPU (T4).
   - No billion-scale test and no per-query recall guarantee.

---

## 7. How to present it

### 7.1 The story in one line

> "Normal IVF gives every question the same effort. We trained a tiny model that runs inside the GPU and
> gives each question only the effort it needs. On real Wikipedia questions that's **1.5× more questions per
> second at the same accuracy**, and we can show exactly where it stops paying off."

### 7.2 Suggested flow (6–8 minutes for this part)

| Step | Time | What to show | What to say |
|---|---|---|---|
| 1. Problem | 45 s | One slide: "same `nprobe` for all" plus the budget histogram | "A quarter of questions need 13 lists or fewer, a quarter need 32 or more, but normal IVF gives everyone about 35." |
| 2. Prior work and gap | 60 s | The comparison table (2.8), cut to 5 rows | "Adaptive probing exists, but always on CPUs. On a GPU there are two new problems: the model must not stall the pipeline, and uneven work must not create stragglers." |
| 3. Idea | 60 s | Two-round diagram (4.2) | "Scan 2 lists, look at what you found, let the model decide the rest, scan only those." |
| 4. Model | 60 s | Gain model vs `nprobe` model; simulation table (5.1) | "Predicting `nprobe` forces every question to chase its hardest neighbour: 16–22%. Predicting neighbours per list with a price λ: 25–28%. The oracle shows the ceiling is 54%." |
| 5. GPU engineering | 60 s | Fused kernel steps; 3.9 → 0.72 ms | "Features, 150 trees and the budget in one kernel: shared memory, warp shuffles. The −1 mask means the scan kernel didn't change." |
| 6. Results | 90 s | **Live dashboard**: Adaptive IVF tab, batch 4096, drag λ | "1.50× normal IVF, 1.53× FAISS, 30% fewer vectors, at recall 0.956. SIFT: 1.22×." |
| 7. Limits | 45 s | Switch batch to 16; stage-time chart | "At small batches the 1 ms model cost dominates. Use normal IVF there. Chunking didn't help round 2, and here's why." |
| 8. Close | 20 s | One line | "A learned, per-question search budget works on a GPU for batched retrieval, and we measured where it doesn't." |

### 7.3 Phrases to use and to avoid

| Say | Don't say |
|---|---|
| "at **equal recall**" | "50% faster" (without the recall) |
| "we found no prior GPU implementation in our search" | "we are the first" |
| "for batched retrieval" | "faster" (unqualified) |
| "the model predicts neighbours per list" | "the AI decides" |
| "FAISS wins above 0.97 recall" (volunteer it) | hiding the FAISS crossover |
| "1.22× on SIFT, 1.50× on Wikipedia" | quoting only the best number |

### 7.4 Demo safety

- Have the dashboard open on the **Adaptive IVF** tab *before* you start: Data = Wikipedia corpus, batch =
  4096.
- This tab reads only saved CSVs, so it works in offline mode (`python -m app.dashboard --offline`) even
  without a GPU.
- Keep `results/rag/fig_adaptive_recall_qps.png` and `fig_adaptive_lists.png` as slide images in case the
  link dies.

---

## 8. Cross-questions and how to answer them

Answers are short on purpose: say the first sentence, then add evidence only if pushed.

### A. Novelty and positioning

**Q1. "Adaptive `nprobe` already exists (Li et al. 2020, DARTH, QASP). What is new?"**
The idea isn't ours, and we cite them. All of them run the search and the model on a CPU, one query at a
time. Our contribution is the GPU side:
- the decision runs inside a fused CUDA kernel, with no host round-trip;
- uneven per-question work executes in a batch through masked work lists;
- we measured whether that causes stragglers on real hardware.
We found no GPU IVF that does this.

**Q2. "How is this different from QASP?"**
- **Same:** both predict per-partition contribution rather than one `nprobe`. That is independent support
  for the design.
- **Different:**
  - QASP runs on a 96-core CPU and adds a reactive correction during the search. We make one decision
    after round 1, because extra checks are synchronisation points on a GPU.
  - Our cost rule trades neighbours against *vectors scanned* with one price λ.
  - We study GPU batch execution.

**Q3. "Isn't this just FAISS with a classifier bolted on?"**
No. FAISS's IVF scan cannot take a different number of lists per query in one batch. We built the IVF engine
ourselves (Contributions A and B), and the per-query mask works because our scan is driven by work lists.
FAISS appears only as a baseline.

**Q4. "Why not just use a graph index like CAGRA or HNSW?"**
Graphs are a different trade-off: higher build cost and memory, and harder to update. IVF is still the
standard for large and updatable collections (FAISS, Milvus, Lance). Our question was how to make IVF itself
smarter on a GPU. Comparing against CAGRA is future work.

### B. Methodology and fairness

**Q5. "Is the comparison fair? `nprobe` jumps in steps."**
Yes, that is exactly why we interpolate.
- We compare at the **exact recall** our method reached, interpolating the baselines' curves between
  measured points.
- The naive "fastest setting reaching 0.95" would have given us +39% on SIFT; we report +22%.
- Both tables are in the dashboard.

**Q6. "Did you tune λ on the test set?"**
- λ is the operating knob, just like `nprobe`. Both are **swept over the same test questions**, and we
  compare whole curves (Figure: recall vs QPS), or points on both curves at equal recall. Neither side gets
  an advantage.
- The *model* never sees test questions: it is trained on SQuAD train, tested on SQuAD validation, and SIFT
  queries 4096+ are never benchmarked.

**Q7. "Is ground truth correct for the Wikipedia corpus?"**
Ground truth is the exact top-64 from our fused brute-force kernel. That kernel is tested against an exact CPU
reference and reaches recall ≥ 0.999 against SIFT1M's published ground truth (Contribution A tests).

**Q8. "Why recall@10?"**
RAG feeds the top 5–10 passages to the LLM, so recall@10 is what limits answer quality. It is also the
standard ANN metric.

**Q9. "Same hardware and same index for FAISS?"**
Same T4, same `nlist` (256 corpus, 1024 SIFT), same queries, batch 4096, timed without host transfers.
FAISS builds its own k-means, so its lists differ slightly. That's why we compare curves rather than one
`nprobe`.

**Q10. "Is the batch-4096 setting realistic for RAG?"**
- **Chat** is batch 1, and there we say normal IVF wins.
- **Batch retrieval** is common:
  - evaluating a RAG system over thousands of questions;
  - re-indexing or de-duplication;
  - serving many users with request batching.
- The dashboard shows both batch sizes.

### C. The machine-learning part

**Q11. "Why gradient-boosted trees, not a neural network?"**
- Tabular features (26 numbers).
- Trees are accurate on tabular data, train in about 11 s, and are trivial to run on a GPU: a few compare
  and branch steps per tree.
- No tensor library is needed in the kernel.
- Li et al. and DARTH made the same choice.

**Q12. "Why predict neighbours per list instead of `nprobe`?"**
- Predicting `nprobe` makes every question chase its farthest neighbour. Simulation: 16–22% saved.
- Per-list gains plus a price let the rule give up a costly far neighbour and spend the work elsewhere:
  25–28%. With perfect predictions it matches the oracle allocation.
- QASP argues the same against PCE-Net.

**Q13. "What do the features capture? Which matter most?"**
They answer one question: is this question near a cluster boundary, and is this list's *nearest part*
close?
- The jump came from the **list features**: the 90th-percentile radius and the nearest sub-centroid.
- Feature importances were logged in the simulation (`results/sift1m/adaptive_sim_features.csv`).

**Q14. "Does the model generalise to new data?"**
- It is trained per index: the features depend on that index's lists.
- Retraining takes about 11 s plus label generation, cheap next to building the index.
- Across question distributions: trained on SQuAD *train*, tested on SQuAD *validation* (different
  articles).
- A shift in question style would need retraining. We say so.

**Q15. "What happens when the model is wrong?"**
- **Under-predict:** we lose some recall on that question, which shows up in the mean recall we report.
- **Over-predict:** we just scan more, which is the normal-IVF case.
- Round 1 always scans 2 lists, so no question gets zero.
- λ shifts the whole trade-off.

**Q16. "Why 150 trees and 15 leaves?"**
These are the settings fixed in the CPU go/no-go simulation, a standard small configuration. We did not tune
them further on the GPU. Fewer trees would cut the batch-1 overhead; that is listed future work, and a fair
point to concede.

### D. The GPU / CUDA part

**Q17. "Why is it slower at batch 1?"**
- One question is one block of 64 threads on one of 40 SMs, so about 2.5% of the GPU.
- Each thread walks 150 trees serially, so the model costs about 0.7–1.0 ms.
- Normal IVF's whole search is about 0.4 ms. Overhead is fixed and doesn't shrink with the batch.

**Q18. "Why one block per query? Couldn't you parallelise more?"**
- At large batches, one block per query fills the GPU and keeps each question's data in shared memory.
- For batch 1 you'd split trees across blocks and add a reduction. That's the future-work fix.

**Q19. "Why fuse 20 kernels into one?"**
- Each launch costs about 5–10 µs plus a global-memory round-trip for intermediate arrays.
- Fusing keeps intermediates in shared memory and registers: 3.9 → 0.72 ms (SIFT, batch 1) and
  44.6 → 5.3 ms (SIFT, batch 4096).

**Q20. "How do you handle different work per query without new kernels?"**
- The −1 mask: lists a question shouldn't scan are set to −1 in a padded 64-wide probe matrix.
- The work-list builder turns them into zero chunks, so the existing chunked scan runs unchanged.
- A test proves `Fixed(m)` equals normal IVF bit-for-bit.

**Q21. "You expected stragglers. Why didn't chunking help round 2?"**
- Thousands of small blocks: the hardware block scheduler dynamically assigns new blocks to free SMs, so
  95–99% of SMs stay busy.
- Chunking fixes imbalance *inside* one huge block (skewed list sizes, Contribution B), not imbalance
  *between* many small blocks.
- We measured it (SM timelines) rather than assuming.

**Q22. "Why can't this be a CUDA Graph?"**
- Round 2's launch size depends on the model's output, so we read the work-item count back to the host.
- A device-side work count (launch a fixed maximum grid and let idle blocks exit) would remove that. Listed
  as future work.

**Q23. "What GPU concepts from the course does this use?"**
- Shared memory staging;
- warp-shuffle reductions;
- one-block-per-item mapping;
- kernel fusion;
- the block scheduler and SM occupancy (timeline instrumentation);
- prefix scans (work lists and the cost rule);
- atomics (in the IVF build).

### E. Results interpretation

**Q24. "Why is the gain bigger on Wikipedia (1.50×) than SIFT (1.22×)?"**
- The questions vary more: real SQuAD questions differ more in difficulty than SIFT queries. The budget
  spread on the corpus is p10 = 10 to p90 = 51 lists; on SIFT it is 6 to 27.
- More spread means more to save.

**Q25. "FAISS beats you above 0.97 recall. Isn't that a failure?"**
- No. At that recall nearly every question needs nearly all 64 lists, so there's nothing to adapt.
- FAISS's scan kernel is more tuned than ours. We say this openly and show the winning band (0.81–0.97 on
  the corpus).

**Q26. "30% fewer vectors but 50% more throughput. How?"**
- Scanning dominates at batch 4096. Doing 30% less work alone gives 1 / 0.70 ≈ 1.43× if time is
  proportional to vectors scanned.
- The remaining few percent fit within run-to-run variation and the baseline's interpolation between
  measured points.
- Don't claim a mechanism beyond "less scanning" unless you have profiled it.

**Q27. "How much does the two-round structure itself cost?"**
- `Fixed(m)` gives the same results as plain IVF and measures the overhead of splitting into two rounds.
- Round 1 is 2 of about 25–35 lists; coarse and merge are under 1% at batch 4096 (Section 5.5).

**Q28. "Is 0.956 recall good enough for RAG?"**
- 0.9–0.95 is a common operating range in ANN benchmarks.
- At 0.956, on average fewer than 0.5 of the 10 true neighbours are missed.
- The method is not tied to 0.95: λ moves along the whole curve. Show the band 0.81–0.97 where it wins.
- We did not measure answer quality versus recall. If asked, say so; it is a fair gap.

### F. Scope and future work

**Q29. "What about latency guarantees? A fixed `nprobe` is predictable."**
That's the planned **C5 budgeted policy**: give each batch exactly the work of fixed `nprobe`
(B = nprobe × batch lists), but let the model distribute it. Same batch cost, so same latency, with higher
recall for the worst-served questions.

**Q30. "Would this scale to a billion vectors?"**
- The method doesn't depend on N: the features and model cost scale with `nlist` and the batch, not the
  database size.
- The saving grows with list size, since each skipped list saves more. We haven't tested beyond 1M
  vectors on a 16 GB T4.

**Q31. "Is there a recall guarantee per question?"**
No. We report the mean and per-question distributions. Guarantee methods (CaST, PQR-Search, 2026) are
complementary and could be combined.

**Q32. "If you had another month?"**
In order:
1. the budgeted policy (C5);
2. a smaller model or tree-parallel kernel for batch 1;
3. a device-side work count, so CUDA Graphs apply;
4. comparison with CAGRA and cuVS IVF.

---

## 9. Numbers cheat sheet

| What | Wikipedia corpus | SIFT1M |
|---|---|---|
| Data | 100k passages, 384-d, `nlist` 256 | 1M vectors, 128-d, `nlist` 1024 |
| Train / test queries | 6,000 SQuAD train / 4,096 SQuAD validation | 5,904 / 4,096 |
| Learned recall at target | 0.956 | 0.952 |
| Learned q/s (batch 4096) | 11,157 | 22,855 |
| Normal IVF q/s at the same recall | 7,424 | 18,726 |
| **Speed-up vs normal IVF** | **1.50×** | **1.22×** |
| Vectors scanned saved | 30% | 22% |
| vs FAISS GPU IVF | 1.53× | 1.07× |
| Winning band (recall) | 0.81–0.97 | 0.95–0.99 |
| Mean lists per question (learned vs normal) | 24.7 vs ≈ 35 | 16.7 vs ≈ 21 |
| Policy stage, batch 1 (fused / CuPy) | 1.02 / 3.49 ms | 0.72 / 3.90 ms |
| Batch-1 p50 (learned vs normal) | 1.68 vs 0.46 ms | 1.53 vs 0.44 ms |
| Round 2, naive vs chunked (batch 64) | 4.25 vs 4.33 ms | 2.44 vs 2.51 ms |
| Biggest block vs average, naive → chunked | 2.18× → 1.17× | 2.15× → 1.23× |
| Simulation saving (gain model / `nprobe` model / oracle) | — | 25–28% / 16–22% / 54% |
| Model | 150 trees, ≤ 15 leaves, 26 features, about 11 s to train | same |

---

## 10. References (IEEE style)

[1] J. Sivic and A. Zisserman, "Video Google: A text retrieval approach to object matching in videos," in
*Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2003, pp. 1470–1477.

[2] H. Jégou, M. Douze, and C. Schmid, "Product quantization for nearest neighbor search," *IEEE Trans.
Pattern Anal. Mach. Intell.*, vol. 33, no. 1, pp. 117–128, Jan. 2011.

[3] J. Johnson, M. Douze, and H. Jégou, "Billion-scale similarity search with GPUs," *IEEE Trans. Big Data*,
vol. 7, no. 3, pp. 535–547, 2021.

[4] H. Ootomo, A. Naruse, C. Nolet, R. Wang, T. Feher, and Y. Wang, "CAGRA: Highly parallel graph
construction and approximate nearest neighbor search for GPUs," in *Proc. IEEE Int. Conf. Data Eng.
(ICDE)*, 2024.

[5] P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. Adv.
Neural Inf. Process. Syst. (NeurIPS)*, 2020.

[6] C. Li, M. Zhang, D. G. Andersen, and Y. He, "Improving approximate nearest neighbor search through
learned adaptive early termination," in *Proc. ACM SIGMOD Int. Conf. Manage. Data*, 2020, pp. 2539–2554.

[7] M. Chatzakis, Y. Papakonstantinou, and T. Palpanas, "DARTH: Declarative recall through early
termination for approximate nearest neighbor search," *Proc. ACM Manage. Data*, vol. 3, no. 4, Art. 242,
2025 (SIGMOD 2026).

[8] H. Ferhatosmanoglu, K. Kumar, T. Wagner, and A. Warfield, "QASP: Query-adaptive robust vector search
policy," in *Proc. IEEE Int. Conf. Data Eng. (ICDE)*, 2027, to appear. arXiv:2607.29606.

[9] J. Mohoney *et al.*†, "Quake: Adaptive indexing for vector search," in *Proc. USENIX Symp. Operating
Syst. Design Implement. (OSDI)*, 2025.

[10] G. Hu *et al.*†, "HAKES: Scalable vector database for embedding search service," arXiv:2505.12524,
2025.

[11] Lance contributors, "perf(vector): support adaptive nprobes in shared-scan batch IVF search," GitHub
pull request #10443, lance-format/lance. [Online]. Available:
https://github.com/lance-format/lance/pull/10443

[12] maxtmiller (GitHub user), "Triangle-inequality list pruning benchmark," GitHub issue #86,
maxtmiller/qann. [Online]. Available: https://github.com/maxtmiller/qann/issues/86

[13] "CLIP: Lightweight cosine-law-based inverted-list pruning for IVF-based vector search,"
arXiv:2606.29968, 2026.

[14] "SieveIVF: Threshold-aware IVF execution for large-scale training data deduplication,"
arXiv:2608.03199, 2026.

[15] X. Zhang, J. Li, B. Zheng, and W. Sun, "Calibrated early termination with bounded optimality gaps for
constrained vector search," arXiv:2611.16148, 2026.

[16] W.-K. Loh and S. Lee, "Per-query recall guarantees for approximate nearest neighbor search in dynamic
vector databases," arXiv:2611.07579, 2026 (submitted to IEEE ICDE 2027).

[17] Y. Xu, Z. Liu *et al.*, "InSituANN: Revisiting IVF for PCIe-efficient billion-scale vector search,"
arXiv:2608.08751, 2026.

**To check before submission (†):**
- the full author lists of [9] and [10], and whether [10] appeared at VLDB 2025;
- the authors of [13] and [14] (fill them in from the arXiv pages);
- PCE-Net is cited only through QASP: read it before citing it directly.
