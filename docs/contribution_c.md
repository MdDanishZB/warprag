# Contribution C: a learned, query-adaptive IVF search on the GPU

**One sentence:** a small gradient-boosted model, evaluated inside a CUDA kernel, decides for every question
how many IVF lists are worth scanning. In batches of thousands of queries this gives **22–50% more queries
per second at the same recall** than a fixed `nprobe`. The model costs about 1 ms per call, so single queries
and small batches stay faster with normal IVF.

All numbers below come from a Tesla T4 (Kaggle). The CSVs and figures are in `results/sift1m/` and
`results/rag/`, and the dashboard's **Adaptive IVF** tab shows them interactively.

## 1. The problem

Normal IVF (ours, FAISS, cuVS) scans the same number of lists, `nprobe`, for every query, so `nprobe` must be
set for the hardest queries. Queries differ a lot. On the Wikipedia corpus, at recall 0.956, normal IVF needs
about 35 lists for every question. The learned policy reaches the same recall with:

- **13 lists or fewer** for a quarter of the SQuAD questions;
- **32 or more** for another quarter, up to all 64 candidates.

A fixed `nprobe` overpays for the easy questions. If the search could stop each question as soon as its
remaining lists are unlikely to help, the work saved on easy questions could go to the hard ones.

A fixed `nprobe` has real advantages: predictable latency, simple batching and no decision overhead. Section 6
shows where those advantages win.

## 2. Related work and what is different here

Per-query adaptive probing is an active research topic, but the published systems target CPUs:

| Work | What it does | Hardware |
|---|---|---|
| Li et al., SIGMOD 2020 ([paper](https://conglongli.github.io/paper/ann-sigmod2020.pdf)) | Learned early termination: gradient-boosted trees predict when to stop each query | CPU (FAISS-based code) |
| DARTH, SIGMOD 2026 ([arXiv 2505.19001](https://arxiv.org/abs/2505.19001)) | Early termination for a declared recall target; reports up to 41.8× on IVF vs no early termination | CPU |
| QASP, 2026 ([arXiv 2607.29606](https://arxiv.org/abs/2607.29606)) | Predicts a recall-vs-rank curve per query, picks the smallest `nprobe` reaching the target; GPU only for batched model inference | CPU search |
| SieveIVF, 2026 ([arXiv 2608.03199](https://arxiv.org/abs/2608.03199)) | Per-query stopping inside batched, partition-major IVF | Not GPU-specific |
| CLIP, 2026 ([arXiv 2606.29968](https://arxiv.org/abs/2606.29968)) | Cosine-law lower bound prunes lists within `nprobe` (5.8–46.7% QPS gains) | CPU, batching not discussed |

Exact pruning with the triangle inequality (centroid distance minus list radius) is known to be too weak in
high dimensions. The CLIP authors note that such bounds collapse as distances concentrate, and a public
benchmark ([maxtmiller/qann#86](https://github.com/maxtmiller/qann/issues/86)) found the exact bound still
scanned 62–100% of lists. We therefore use a learned predictor, not a bound.

**What this project adds:**
1. The decision is made **on the GPU, inside the search pipeline**: one fused CUDA kernel computes the
   features, walks the trees and picks the budget, with no host round-trip.
2. **Variable per-query work in a GPU batch**, through the masked chunked work lists of Contribution B,
   measured with SM timelines.
3. A **gain model** (neighbours per list) with a one-knob cost rule, rather than a model that predicts
   `nprobe` directly. The simulation showed this matters (section 4.1).

We make no "first" claim. Our literature search found no GPU IVF that adapts per query, but the idea of
adaptive probing is not ours.

## 3. Method

### 3.1 Two-round search (`engine/adaptive.py`)

| Step | What runs | Kernel |
|---|---|---|
| Coarse | Fused top-64 nearest centroids per query, **keeping their distances** | `fused_search` (Contribution A) |
| Round 1 | Scan the first `p1 = 2` lists of every query | chunked IVF scan (Contribution B) |
| Policy | Features → trees → budget `m[q]` per query | `adaptive_policy.cu`, one block per query |
| Round 2 | Scan lists `p1 … m[q]−1`: a `(nq, 64)` probe matrix with skipped entries set to −1 | chunked scan, unchanged |
| Merge | Round 1 and round 2 top-k → final top-k | `merge_uniform` |

The −1 entries produce zero chunks in `make_work_items`, so per-query budgets need **no change to the scan
kernels**. `Fixed(m)` (every query gets `m` lists through the same two rounds) returns exactly the same
results as normal IVF at `nprobe = m`, which is a GPU test.

### 3.2 What the model predicts

For each query and each candidate list at rank `j ≥ p1`, the model predicts **how many of the query's true
top-10 neighbours that list holds**. Labels are exact and cheap: the rank of the list holding each true
neighbour.

**Cost rule.** Each query scans the prefix of its ranked lists that maximises

```
   predicted neighbours found  −  λ × vectors scanned
```

This is a cumulative-sum argmax per query (no sort). λ, the "price of one vector", is the single knob that
traces the recall/throughput curve. With perfect gains this rule matches the best possible allocation
(section 4.1).

### 3.3 Features (26) and model

The 26 features fall into three groups:

- **Query (16):**
  - centroid distances `d_c[1..8] / d_c[0]`;
  - log `d_c[0]`, log of the round-1 best and k-th distance;
  - k-th distance vs the next centroid;
  - the 1st-to-k-th gap;
  - how many centroids are closer than the k-th distance;
  - round-1 vectors scanned;
  - ‖q‖.
- **Query × list (6):** rank, log rank, and that list's centroid distance relative to `d_c[0]`, the k-th
  distance, and the gap; log list size.
- **List (4):** each list's 90th-percentile radius, and the nearest of 8 **sub-centroids** per list (a
  k-means inside every list, computed once at build time), relative to the k-th distance and `d_c[0]`.

**Model:** scikit-learn `HistGradientBoostingRegressor` (150 trees, ≤ 15 leaves, squared error). It is
trained on held-out queries, never the test queries: SIFT queries 4096–9999, and 6,000 SQuAD *train*
questions for the Wikipedia corpus. Training takes about 11 s. The trees are exported to flat arrays
(`results/<ds>/adaptive_model.json`) and evaluated on the GPU.

### 3.4 The fused policy kernel (`kernels/adaptive_policy.cu`)

There is one block (64 threads) per query:

1. Stage the query and its 64 centroid distances in shared memory.
2. One warp per candidate list computes the 8 sub-centroid distances, with lanes striding over the
   dimensions and a warp-shuffle reduction.
3. Thread 0 computes the query features; one thread per list computes the list features.
4. Each thread walks all trees for its (query, list) pair.
5. Thread 0 runs the prefix scan and the argmax, and writes `m[q]`.

The first version did this in about 20 CuPy kernels. Fusing it cut the policy stage from 3.9 → 0.72 ms
(SIFT, batch 1) and from 44.6 → 5.3 ms (SIFT, batch 4096).

## 4. Results

### 4.1 Go/no-go simulation (CPU, SIFT1M, before writing any CUDA)

The simulation used faiss-cpu IVF (nlist 1024) and the exact per-query labels.

| Policy | Vectors saved vs fixed `nprobe` at recall 0.95 |
|---|---|
| Model that predicts `nprobe` per query (first idea) | 16–22% |
| **Gain model + cost rule + list features** | **25–26%** (25–28% at 0.98) |
| Best possible allocation (oracle) | 54% (46% at 0.90, 63% at 0.98) |

The gain model also scanned 32–45% fewer vectors than the no-ML distance-ratio rule.

Predicting `nprobe` per query is capped: even a perfect version makes every query find its hardest
neighbour. The gain rule can give up a far-away neighbour that would cost too much, which is how the oracle
saves 54%. The remaining gap to the oracle is down to prediction quality, not the rule.

### 4.2 GPU results, batch 4096 (throughput)

Comparisons are at **equal recall**. The rivals' recall/throughput curves are interpolated (log-linearly)
between their measured `nprobe` values, at exactly the recall the learned policy reached. The dashboard table
also lists the raw "fastest measured setting reaching the target".

**Wikipedia corpus** (100k MiniLM passages, 384-d, nlist 256; 4,096 SQuAD validation questions):

| Recall (learned) | Learned q/s | Normal IVF q/s | Speed-up | Vectors saved | vs FAISS IVF |
|---|---|---|---|---|---|
| 0.905 | 23,327 | 17,552 | **1.33×** | 30% | 1.71× |
| 0.956 | 11,157 | 7,424 | **1.50×** | 30% | 1.53× |
| 0.980 | 4,851 | 4,453 | 1.09× | 10% | **0.78×** |

**SIFT1M** (1M vectors, 128-d, nlist 1024; 4,096 queries):

| Recall (learned) | Learned q/s | Normal IVF q/s | Speed-up | Vectors saved | vs FAISS IVF |
|---|---|---|---|---|---|
| 0.920 | 30,195 | 25,897 | 1.17× | 20% | 0.96× |
| 0.952 | 22,855 | 18,726 | **1.22×** | 22% | 1.07× |
| 0.984 | 14,279 | 10,456 | **1.37×** | 28% | 1.22× |

Other findings:

- **Where it wins.** The learned policy is the fastest engine (beating both normal IVF and FAISS) for recall
  **0.81–0.97** on the Wikipedia corpus and **0.95–0.99** on SIFT1M. Below that range the two-round overhead
  is not worth it; above it almost every query needs almost every list. On the corpus, FAISS's plain scan is
  faster there.
- **The no-ML distance-ratio rule** (keep scanning while the next centroid is within τ × the current k-th
  distance) is slower than plain IVF except near recall 0.98, where all policies scan almost everything. At
  recall ≥ 0.95 on the corpus it manages 5,596 q/s vs 8,163 for plain IVF.
  The learning is what makes this work.
- **Budgets really differ.** On the corpus at recall 0.956 the model gives 10% of questions ≤ 10 lists and
  10% ≥ 51 lists (mean 24.7). Normal IVF would need 32–40 lists for every question.
  (`fig_adaptive_lists.png`)

![Recall vs throughput, Wikipedia corpus](../results/rag/fig_adaptive_recall_qps.png)

### 4.3 Where the time goes (ms per call, `adaptive_profile.csv`)

| Data, batch | Coarse | Round 1 | **Policy (fused)** | Policy (CuPy) | Round 2 | Merge |
|---|---|---|---|---|---|---|
| Corpus, 1 | 0.30 | 0.24 | **1.02** | 3.49 | 0.34 | 0.19 |
| Corpus, 16 | 0.45 | 0.35 | **0.80** | 3.65 | 1.29 | 0.03 |
| Corpus, 4096 | 7.9 | 25.7 | **11.2** | 23.7 | 303 | 0.11 |
| SIFT1M, 1 | 0.25 | 0.24 | **0.72** | 3.90 | 0.28 | 0.32 |
| SIFT1M, 4096 | 5.7 | 20.8 | **5.3** | 44.6 | 147 | 0.06 |

At batch 4096 the policy is 3% of the call (corpus) and saves far more than that in round 2. At batch 1 it is
the largest stage.

## 5. Honest negatives

1. **Single queries get slower.**
   - Batch-1 p50 is 1.5–1.8 ms for the learned policy vs 0.4–0.7 ms for normal IVF.
   - The model alone costs 0.7–1.0 ms. With one block per query, a single query runs the whole policy on one
     of the 40 SMs, and each thread walks 150 trees for its list.
   - For one-question-at-a-time RAG, normal IVF (or IVF + CUDA Graph, Phase 5) is the right choice.
2. **Small batches lose too.** At batch 16 the learned policy runs at 0.6–0.9× the throughput of normal IVF
   at the same recall on both datasets, even though it still scans 20–30% fewer vectors. The fixed policy
   cost does not shrink with the batch.
3. **Chunking does not speed up round 2.**
   - We expected per-query budgets to cause stragglers that the chunked scan would remove. The chunked scan
     does even out the work per block: the biggest block drops from 2.2× to 1.2× the average on both datasets.
   - Round 2 is not faster: 4.25 vs 4.33 ms (corpus), 2.44 vs 2.51 ms (SIFT), batch 64.
   - With thousands of small blocks the GPU's block scheduler already keeps 95–99% of SMs busy. The imbalance
     is between blocks, which the hardware schedules dynamically, not inside one long block.
   - The chunked path stays because it is never worse and it matters on skewed indexes (Contribution B), but
     we do not claim a straggler win here.
4. **Very high recall.** Above about 0.97 on the corpus, FAISS's IVF scan is faster than ours. The learned
   policy cannot save much when nearly every query needs all 64 candidate lists.
5. **One host sync remains.** The number of round-2 work items is read back to size the launch, so this path
   cannot be captured in a CUDA Graph yet.

## 6. Future work

- **Budgeted policy (planned C5).** Answers the "fixed `nprobe` gives predictable latency" objection: give
  each batch the same total work as fixed `nprobe` (B = nprobe × batch lists), but hand it out unevenly
  using the model's predicted gains. Same cost per batch, higher recall for the worst-served queries.
- **A cheaper model for batch 1:** fewer trees, or features from round 1 only.
- **A device-side work count**, removing the host sync so that CUDA Graphs apply.

## 7. Reproduce

```bash
python3 bench/adaptive_sim.py                     # 4.1, CPU (Mac), needs SIFT1M + faiss-cpu
python3 tests/test_adaptive_cpu.py                # CPU tests: labels, features, tree export
```

On a Kaggle T4 (notebook `notebooks/kaggle_runner.ipynb`, Contribution C cells):

```bash
python -m pytest tests/test_adaptive.py -q        # Fixed(m) = normal IVF, fused policy = CuPy policy, ...
python -m bench.run_bench --dataset sift1m --sections adaptive
python -m rag.queries                             # SQuAD questions + exact ground truth on the corpus
python -m bench.run_bench --dataset rag --nlist 256 --chunk 128 --sections ivf,adaptive --no-cpu
python -m bench.plots --dataset rag
python -m rag.pipeline "What causes the seasons on Earth?" --engine warprag-ivf-adaptive
```

| File | Role |
|---|---|
| `engine/adaptive.py` | `AdaptiveIVF`, the policies (`Fixed`, `RatioRule`, `Gain`, `Planned`), list summaries |
| `kernels/adaptive_policy.cu`, `kernels/tree_predict.cu` | Fused policy kernel; standalone tree kernel |
| `bench/adaptive_common.py` | Features, labels, the cost rule, tree export (NumPy and CuPy) |
| `bench/adaptive_train.py`, `bench/adaptive_sim.py` | GPU training data and fit; the CPU go/no-go simulation |
| `bench/run_bench.py` (`adaptive` section) | Sweeps, latency, per-stage profile, round-2 timelines |
| `rag/queries.py` | SQuAD question set (train/test) with exact top-64 on the corpus |
| `app/dashboard.py` (Adaptive IVF tab) | Interactive results |
