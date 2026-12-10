# WarpRAG, explained from scratch

This document explains the whole WarpRAG project in plain language, as if you have never seen it before. It
starts with the basic ideas (what a vector is, what "search" means here, what a GPU does), builds up to each
part of the project, and spends the most time on the main new idea: **adaptive IVF**.

You can read it top to bottom. Every term is explained the first time it appears, and there is a glossary at
the end.

---

## Contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [Basic ideas you need first](#2-basic-ideas-you-need-first)
3. [What is RAG, and how does WarpRAG do it?](#3-what-is-rag-and-how-does-warprag-do-it)
4. [Is an LLM used?](#4-is-an-llm-used)
5. [How WarpRAG differs from a standard RAG system](#5-how-warprag-differs-from-a-standard-rag-system)
6. [The GPU in five minutes](#6-the-gpu-in-five-minutes)
7. [Exact search: the two-step kernel and the fused kernel](#7-exact-search-the-two-step-kernel-and-the-fused-kernel)
8. [IVF: searching only the right groups](#8-ivf-searching-only-the-right-groups)
9. [How our IVF is different: the chunked scan](#9-how-our-ivf-is-different-the-chunked-scan)
10. [Adaptive IVF: the main contribution](#10-adaptive-ivf-the-main-contribution)
11. [How we measure: metrics and baselines](#11-how-we-measure-metrics-and-baselines)
12. [Results, engine by engine](#12-results-engine-by-engine)
13. [The dashboard: what it is and how to use it](#13-the-dashboard-what-it-is-and-how-to-use-it)
14. [How everything fits together (code map)](#14-how-everything-fits-together-code-map)
15. [Honest limits](#15-honest-limits)
16. [Glossary](#16-glossary)

---

## 1. The project in one minute

**WarpRAG is a search engine, written from scratch for the GPU, that finds the right passages for an AI
assistant to read before it answers a question.**

When you ask "What causes the seasons on Earth?", an AI assistant does not know the answer from memory alone
in a reliable way. A **RAG** system (Retrieval-Augmented Generation) first *searches* a library of text for
the passages most related to the question, then gives those passages to a language model, which writes the
answer from them.

The search step is what WarpRAG is about. We wrote three generations of GPU search engines in CUDA (the
language for programming NVIDIA GPUs), each adding one idea:

| Contribution | Name in the code | The idea in one line |
|---|---|---|
| **A** | `warprag-fused` | Compare the question with every passage *and* keep the best ones in a single GPU program, so the GPU never writes the huge table of all scores to memory |
| **B** | `warprag-ivf` (chunked) | Search only the most promising groups of passages, and split the work evenly so no part of the GPU sits idle |
| **C** | `warprag-ivf-adaptive` | A small machine-learning model decides, **for each question separately**, how many groups are worth searching, and the GPU searches exactly that much |

Contribution C is the main research idea. Normal search engines spend the same effort on every question; ours
spends little on easy questions and more on hard ones. On real questions over a Wikipedia library, that
answers **1.5× more questions per second at the same accuracy** when many questions arrive together.

Everything runs on a single NVIDIA **Tesla T4** GPU (on Kaggle), and a live, animated **dashboard** lets you
try it all with your own questions.

---

## 2. Basic ideas you need first

### 2.1 Turning text into numbers: embeddings

A computer cannot compare meanings directly, so we turn every piece of text into a list of numbers called an
**embedding** (or a **vector**). A small neural network, **MiniLM** (`all-MiniLM-L6-v2`), reads a sentence
and outputs **384 numbers**.

The key property: **texts with similar meaning get similar numbers.**

```
"What causes the seasons?"           → [ 0.12, -0.40,  0.07, …  0.33 ]   (384 numbers)
"Earth's tilt makes summer and winter" → [ 0.10, -0.38,  0.09, …  0.31 ]   ← very close
"How do bees make honey?"             → [-0.52,  0.21, -0.66, … -0.08 ]   ← far away
```

You can picture each embedding as a point in a space with 384 directions. We cannot draw 384 dimensions, but
the idea is the same as points on a map: related texts sit close together.

```
          ● bees make honey
                                     ● pollen
                                       ● flowers

   ● seasons question
     ● Earth's tilt passage
   ● summer and winter                     ● volcanoes
                                             ● lava
```

### 2.2 "Close" means small distance

To measure how close two vectors are we use the **squared Euclidean distance (L2)**: subtract them number by
number, square each difference, and add everything up. Small distance = similar meaning.

```
distance(q, x) = (q₁ − x₁)² + (q₂ − x₂)² + … + (q₃₈₄ − x₃₈₄)²
```

Because MiniLM's vectors are normalised to length 1, ranking by this distance gives exactly the same order as
ranking by **cosine similarity**, the usual measure for text.

A useful trick the kernels use: the distance can be rewritten as

```
‖q − x‖² = ‖q‖² + ‖x‖² − 2 · (q · x)
```

The lengths ‖x‖² of all passages can be computed once in advance, so the real work per pair is one **dot
product** `q · x` (384 multiplications and additions).

### 2.3 Nearest-neighbour search, top-k and recall

**Nearest-neighbour search** means: given a question vector *q* and a database of *N* passage vectors, find
the *k* passages with the smallest distance. These are the **top-k** results (we use k = 5 for answers and
k = 10 when measuring accuracy).

- **Exact search** (also "brute force" or "flat") compares *q* with all *N* passages. It is always correct,
  but its cost grows with *N*.
- **Approximate search** (ANN) looks at only *some* passages. It is much faster but can miss a few of the
  true best ones.

To measure how good an approximate search is we use **recall@10**:

```
recall@10 = (how many of the true 10 nearest passages we found) / 10
```

Recall 0.95 means that on average 9.5 of the 10 true best passages were found. Every speed number in this
project is reported **together with its recall**, because you can always go faster by being less accurate.

### 2.4 The two datasets

| Dataset | What it is | Size | Vector length | Used for |
|---|---|---|---|---|
| **Wikipedia corpus** | Simple English Wikipedia, cut into passages of about 150 words | 100,000 passages | 384 (MiniLM) | The RAG application and all live demos |
| **SIFT1M** | A standard benchmark of image descriptors with known answers | 1,000,000 vectors | 128 | Fair, repeatable speed benchmarks |

For the adaptive IVF work on the Wikipedia corpus we also use **real questions** from **SQuAD** (a public
dataset of questions people wrote about Wikipedia articles): 6,000 questions to train the model and 4,096
*different* questions to test it.

---

## 3. What is RAG, and how does WarpRAG do it?

**RAG = Retrieval-Augmented Generation.** Instead of asking a language model to answer from memory (where it
may invent things), we first **retrieve** relevant text and let the model **generate** an answer from it.

```mermaid
flowchart LR
    Q["Your question"] --> E["1. Embed<br/>MiniLM → 384 numbers"]
    E --> S["2. GPU search<br/>WarpRAG finds the 5 closest<br/>of 100,000 passages"]
    S --> P["3. The 5 passages<br/>numbered [1] … [5]"]
    P --> L["4. Language model<br/>writes the answer, citing [n]"]
    L --> A["Answer with sources"]
```

Step by step, for "What causes the seasons on Earth?":

1. **Embed:** MiniLM turns the question into 384 numbers (about 8–10 ms).
2. **Search:** WarpRAG compares those numbers with the 100,000 stored passage vectors on the GPU and returns
   the 5 closest (about 1 ms).
3. **Assemble:** the 5 passages are numbered and put into a prompt: "Answer using only these passages, cite
   them like [2]."
4. **Generate:** the language model writes a few sentences, e.g. "The seasons are caused by the tilt of
   Earth's axis [1] …" (about 1–2 s).

**Amdahl's law in action.** Look at the times: the search is about 1 ms out of roughly 1.5–2 s in total, so
less than 0.1%. Making search faster barely changes the time *one* user waits. Fast search matters when the
library is huge (millions of passages) or when many questions arrive at once, which is exactly where
Contribution C helps. The dashboard shows this split live (Section 13).

---

## 4. Is an LLM used?

**Yes, but only as the "writer", and it is not the project's contribution.**

- The answer writer is **Qwen2.5-0.5B-Instruct**, a small open language model (0.5 billion parameters) that
  runs locally on the same T4 GPU in half precision (FP16). It fits next to the search indexes in 16 GB of
  GPU memory.
- It writes answers token by token; the dashboard streams them word by word as they are written.
- You can switch it off (`--no-llm`) and the system still shows the retrieved passages.
- **MiniLM**, which makes the embeddings, is a small neural network too, but it is an *encoder*, not a
  chat model.
- **Or Gemini through the API.** With a Gemini API key (`GEMINI_API_KEY`, on Kaggle from *Secrets*), the
  answers are written by **Gemini Flash** (Google's `gemini-flash-latest` model) instead. Answers are better, and the
  T4 stays free for search. The questions and the retrieved passages are sent to Google. If the API fails, the
  page says so and still shows the passages (`--llm-backup` also keeps the local model as a backup).
- Either way, the answer is written **outside the GPU lock**: a slow answer never blocks another user's search.

Everything the project is graded on (the kernels, IVF, the chunked scan, the adaptive model) is the
**search**, which uses no LLM at all.

---

## 5. How WarpRAG differs from a standard RAG system

A typical RAG system takes an off-the-shelf vector database or library (FAISS, Milvus, cuVS) and treats search
as a black box. WarpRAG differs in three ways:

| | Standard RAG | WarpRAG |
|---|---|---|
| **Search engine** | A library (FAISS etc.) | Written from scratch in CUDA: distance kernels, top-k selection, k-means, IVF, scheduling, the adaptive policy |
| **Effort per question** | The same for every question (a fixed setting such as `nprobe = 16`) | **Learned per question**: easy questions stop early, hard ones search more (Contribution C) |
| **GPU load balance** | Whatever the library does | Measured block by block on the GPU and balanced with a chunked scan (Contribution B) |
| **Engine choice** | Fixed | A **router** picks normal or adaptive IVF from measurements, depending on how many questions arrive together |
| **Visibility** | A black box | Every stage is timed and shown live in the dashboard |

The language model, the prompt and the "retrieve then generate" flow are the same as in any RAG system.

---

## 6. The GPU in five minutes

A **CPU** has a few powerful cores that do one thing after another very quickly. A **GPU** has thousands of
small cores that do *the same kind of work on lots of data at once*. Comparing one question with 100,000
passages is a perfect GPU job: 100,000 independent dot products.

```
CPU:  [core][core][core][core]                   → a few tasks at a time, very fast each

GPU:  ┌─SM─┐┌─SM─┐┌─SM─┐ … 40 SMs on a T4 …┌─SM─┐
      │▮▮▮▮││▮▮▮▮││▮▮▮▮│                   │▮▮▮▮│   → thousands of threads at once
      └────┘└────┘└────┘                   └────┘
```

The words used in this project:

| Term | Meaning |
|---|---|
| **Kernel** | A function that runs on the GPU, launched with many threads at once |
| **Thread** | One tiny worker. Thousands run together |
| **Warp** | A group of 32 threads that execute in lock-step. Threads in a warp can swap values directly with **warp shuffles**, which is very fast |
| **Block** | A team of threads (for example 256) that runs on one SM and shares a small, fast **shared memory** |
| **SM** (Streaming Multiprocessor) | One of the GPU's 40 "mini-processors" on a T4. The GPU spreads blocks across SMs |
| **Global memory** | The GPU's main memory (16 GB on a T4): big but slow compared to shared memory and registers |
| **Registers** | Each thread's private, fastest storage |

Two rules of thumb explain most of our kernel designs:

1. **Memory is the bottleneck.** Reading data from global memory costs far more than the arithmetic on it.
   Good kernels read each byte as few times as possible.
2. **Keep every SM busy.** If a few blocks take much longer than the rest, the other SMs finish early and
   sit idle. That idle time at the end is the **tail**.

---

## 7. Exact search: the two-step kernel and the fused kernel

Both engines in this section are **exact**: they compare the question with *every* passage, so recall is
always 1.0. They differ in *how* they organise the work.

### 7.1 `warprag-twostep` (Phase 1): compute everything, then pick the best

```
Step 1  distance kernel                Step 2  top-k kernel
┌──────────────────────────┐            ┌──────────────────────────┐
│ for every (question,     │  writes    │ reads the whole table    │
│ passage) pair: compute   │ ────────▶  │ back and keeps the best  │ ──▶ top-k
│ the score (tiled in      │  a big     │ k per question           │
│ shared memory)           │  table     │ (warp-select)            │
└──────────────────────────┘  to GPU    └──────────────────────────┘
                              memory
```

- **Step 1** computes the score `‖x‖² − 2 q·x` for every question–passage pair. It uses **tiling**: blocks
  load a tile of the database into shared memory once and reuse it, instead of every thread reading global
  memory separately.
- **Step 2** reads all those scores back and keeps the best k per question with a **warp-select**: each warp
  keeps a small sorted list in registers and merges with warp shuffles.
- **The cost:** the full table of scores is written to global memory and read back. For 4,096 questions × 1M
  vectors that would be 16 GB, so it is done in chunks of about 1 GB.

### 7.2 `warprag-fused` (Phase 2, Contribution A): one pass, never write the table

```
fused kernel
┌───────────────────────────────────────────────────────────┐
│ for each tile of the database:                            │
│     compute scores for this tile           (registers)    │
│     immediately offer them to the warp's running top-k    │ ──▶ top-k
│ the big table of scores never exists                      │
└───────────────────────────────────────────────────────────┘
```

The fused kernel computes a score and **immediately** decides whether it belongs in the top-k, keeping the
running best list in registers. The table of all scores is never written, so memory traffic drops sharply.
It picks between two layouts by batch size:

- **`q1`** (1–3 questions): one question per block; the block's 8 warps scan different parts of the database
  and merge at the end.
- **`q8`** (4 or more questions): 8 questions per block; each database tile is loaded into shared memory once
  and reused by all 8 questions.

**How the results differ** (SIFT1M, 1M vectors, T4):

| | Two-step | Fused |
|---|---|---|
| Single question | baseline | **2.85× faster** (≈ 390 questions/s, streaming about 200 GB/s, close to the T4's memory limit) |
| Large batches (thousands of questions) | Can use cuBLAS (NVIDIA's matrix-multiply library) for step 1 | Our hand-written loops are slower than cuBLAS and FAISS here (libraries are about 4.5–5.5× faster) |
| Recall | 1.0 | 1.0 |

**In short:** fusing wins whenever memory traffic is the bottleneck, which is the case for a single question,
exactly how a chatbot is used. For huge batches the problem becomes arithmetic-heavy, and the libraries'
highly tuned matrix multiplication wins.

---

## 8. IVF: searching only the right groups

Exact search reads all *N* vectors for every question. With 1M or 10M vectors that gets slow. **IVF**
(Inverted File Index) is the standard way to avoid it.

### 8.1 The idea: a library with sections

Imagine a library with 100,000 books but no catalogue. To find books about volcanoes you would check every
shelf. If the books are sorted into 256 **sections** (geology, astronomy, biology …), you go straight to the
two or three sections that match and skip the rest.

IVF does exactly that with vectors:

```mermaid
flowchart TB
    subgraph Build["Build (once)"]
        D["100,000 passage vectors"] --> K["k-means clustering<br/>finds 256 group centres"]
        K --> G["Each passage goes into the list<br/>of its nearest centre"]
    end
    subgraph Search["Search (every question)"]
        Q["Question vector"] --> C["1. Coarse step<br/>distance to the 256 centres"]
        C --> P["2. Pick the nprobe nearest groups<br/>(e.g. 16)"]
        P --> S["3. Scan only those lists<br/>(exact distances inside them)"]
        S --> T["Top-k from those lists"]
    end
```

**Building the index (once):**

1. **k-means clustering** (run on the GPU) finds `nlist` **centroids**: points that sit in the middle of
   groups of similar vectors. We use `nlist = 256` for the Wikipedia corpus and `1024` for SIFT1M.
2. Every passage is assigned to its **nearest centroid**. The passages of one centroid form that group's
   **list** (also called a cluster, group or partition).

**Searching (every question):**

1. **Coarse step:** compute the distance from the question to all 256 centroids (cheap: 256 vectors, not
   100,000).
2. **Probe:** take the `nprobe` nearest centroids.
3. **Scan:** compare the question exactly with the passages in those `nprobe` lists only.

```
        ┌───────┐      ┌───────┐
        │ list 7│      │list 42│        ★ = question
   ●●●  │ ●●●●  │  ★   │ ●●●●● │        the nearest centres' lists are scanned,
        └───────┘      └───────┘        all the others are skipped
   ┌───────┐                 ┌───────┐
   │list 13│   (skipped)     │list 99│
   └───────┘                 └───────┘
```

### 8.2 The knob: `nprobe`, and why IVF can miss things

- **Small nprobe** (e.g. 1): very fast, but a true neighbour that lives in a neighbouring group is missed.
- **Large nprobe** (e.g. 64): finds almost everything, but scans much more.

A question near the **border** between two groups is the classic hard case: its true neighbours are spread
over several groups, so it needs a larger nprobe than a question sitting in the middle of one group.

```
   group A          group B
  ●  ●  ●   ★  │  ●  ●  ●        ★ near the border: its true neighbours are in A *and* B
  ●  ●     ● ● │ ● ●  ●          → needs both groups scanned
```

**This is the key weakness that Contribution C attacks:** normal IVF uses **one nprobe for every question**,
so it must be set high enough for the hard border questions, and the easy questions pay that price too.

### 8.3 The naive GPU scan (`warprag-ivf`, Phase 3)

The straightforward GPU version launches **one block per (question, probed list)**. Each block scans its
whole list and keeps the top-k. Results are merged per question at the end.

This is correct, and on SIFT1M our IVF matches FAISS's recall within ±0.003 at every nprobe, at about 0.85× of
FAISS's throughput. With a **CUDA Graph** (record the sequence of GPU launches once and replay it with one
call) a single question takes **0.24 ms, 25% faster than FAISS IVF (0.32 ms)**.

But there is a problem, explained next.

---

## 9. How our IVF is different: the chunked scan

### 9.1 The problem: lists have very different sizes

k-means does not make equal-sized groups. Some lists hold a few dozen passages, others thousands. With one
block per list, a block with a huge list runs far longer than the rest:

```
time ─────────────────────────────────────────▶
SM 0  [list A: huge ██████████████████████████]
SM 1  [list B ███]            idle ............
SM 2  [list C █]              idle ............
SM 3  [list D ████]           idle ............
                              ↑ most SMs wait for SM 0: the "tail"
```

### 9.2 The fix (Contribution B): cut lists into equal pieces

The **chunked scan** cuts every probed list into **work items** of at most `chunk` vectors (128 on the
corpus, 512 on SIFT1M). Each block scans one chunk, so no block has much more work than another, and the GPU's
scheduler hands chunks to whichever SM is free:

```
time ──────────────────────────▶
SM 0  [A1][A2][A3][B1]
SM 1  [A4][A5][C1][D1]
SM 2  [A6][A7][D2][..]
SM 3  [A8][B2][D3][..]           ← every SM busy until the end; finishes sooner
```

The partial top-k lists from all chunks of a question are merged at the end. Building the list of work items
uses a **prefix sum** (a running total, computed in parallel) to know where each chunk starts.

**How we know it works:** every block records which SM it ran on and its start and end clock (a **per-block
SM timeline**). On SIFT1M with a skewed index:

| | Naive | Chunked |
|---|---|---|
| SMs busy (on average over the kernel) | 90% | **99%** |
| Time spent waiting for the last blocks (tail) | 16% | **9%** |
| Biggest block's work vs the average | 4.5× | **1.2×** |

The dashboard's **Inside the GPU** tab plays these real timestamps back like a video.

**When chunking helps:** uneven list sizes and small batches. With very large batches there are so many
blocks that the GPU's own scheduler already keeps the SMs busy, and chunking costs a little extra merging.

---

## 10. Adaptive IVF: the main contribution

This is the heart of the project. Take your time with this section.

### 10.1 The problem in one picture

Normal IVF gives every question the same budget. To reach recall 0.95 on the Wikipedia corpus it must scan
about **35 groups for every question**. But questions differ hugely in how many groups they really need:

```
groups really needed to find the true neighbours (one bar per question type)

easy  (centre of a topic)   ██                              2–5 groups
medium                       ███████████                    10–20 groups
hard  (between topics)       ████████████████████████████   40+ groups

normal IVF                   █████████████████ for EVERY question (≈ 35)
                             → wasted on the easy ones, maybe too little for the hardest
```

When our learned model sets the budget per question at the same recall (0.956), the 4,096 test questions get:

| Share of questions | Groups scanned |
|---|---|
| 10% | 10 or fewer |
| 25% | 13 or fewer |
| 50% (median) | 19 or fewer |
| 25% | 32 or more |
| 10% | 51 or more (up to all 64 candidates) |
| **Average** | **24.7** (normal IVF: ≈ 35 for everyone) |

Fewer groups means fewer vectors compared, which means more questions answered per second.

### 10.2 The big question: how do we know how much a question needs, *before* searching?

We cannot know for sure without doing the search. But we can **predict** it from cheap clues, the way a
doctor estimates how serious an injury is from a quick look before running every test. The clues come from a
**quick first look** at the two nearest groups.

That is why adaptive IVF searches in **two rounds**.

### 10.3 The two-round search, step by step

```mermaid
flowchart TB
    Q["Question vector"] --> C["1. Coarse step (GPU)<br/>rank the 64 nearest groups<br/>and keep their distances"]
    C --> R1["2. Round 1 (GPU, chunked scan)<br/>scan the 2 nearest groups<br/>→ a first top-10"]
    R1 --> F["3. Policy kernel (GPU)<br/>26 clues → 150 small decision trees<br/>→ predicted neighbours in each of groups 3…64<br/>→ cost rule picks the budget m"]
    F --> R2["4. Round 2 (GPU, same chunked scan)<br/>scan groups 3 … m<br/>(a different m for every question)"]
    R2 --> M["5. Merge round 1 + round 2<br/>→ final top-10"]
```

| Step | What happens | Why |
|---|---|---|
| **1. Coarse** | The question is compared with all centroids; the 64 nearest are kept *with their distances* (normal IVF throws the distances away) | The distances are clues: is there one clear nearest group, or several at similar distances? |
| **2. Round 1** | Every question scans its **2** nearest groups (`p1 = 2`) | A cheap first look: how good are the best passages found so far? |
| **3. Policy** | A small model predicts, for each of the remaining 62 candidate groups, how many true neighbours it holds. A cost rule turns that into a budget *m* (how many groups in total) | Decides the per-question effort |
| **4. Round 2** | Scans groups 3 to *m*: a few for easy questions, many for hard ones | Spends effort only where it is predicted to pay off |
| **5. Merge** | Combines both rounds' results into the final top-10 | Same output format as any search engine |

All five steps run **on the GPU**. Nothing goes back to the CPU to make the decision.

### 10.4 What exactly does the machine-learning model do?

This is the part people most often misunderstand, so here it is precisely.

**The model does not predict "how many groups to search".** It predicts something simpler and more useful:

> For a given question and a given candidate group, **how many of the question's true 10 nearest passages
> are in that group?**

So for one question the model outputs a row of numbers, one per candidate group:

```
candidate group (ranked by distance):   3     4     5     6     7     8    …    64
predicted true neighbours inside:      1.8   1.1   0.6   0.3   0.2   0.1   …   0.0
```

Then a separate, simple **cost rule** (not machine learning) decides where to stop.

**The model, concretely:**

| Item | Value |
|---|---|
| Type | **Gradient-boosted decision trees** (scikit-learn `HistGradientBoostingRegressor`) |
| Size | 150 small trees, each with at most 15 leaves |
| Input | 26 numbers ("features") per (question, candidate group) pair |
| Output | Predicted number of true neighbours in that group (0 to 10) |
| Training data | 6,000 SQuAD *training* questions on the Wikipedia corpus (5,904 held-out queries on SIFT1M). The 4,096 test questions are never seen in training |
| Labels | Exact and cheap: for each training question, find its true 10 nearest passages with exact search, look up which group each one lives in, and count per group |
| Training time | About 11 seconds |
| Where it runs | Inside a CUDA kernel on the GPU (the trees are exported to flat arrays) |

**What is a gradient-boosted decision tree?** A **decision tree** asks a sequence of yes/no questions about
the inputs ("is the distance to this group more than 1.3× the distance to the nearest group?") and ends in a
leaf with a number. **Boosting** trains many small trees one after another, each correcting the mistakes of
the ones before; the prediction is the sum of all trees. Trees work very well on this kind of tabular input,
train in seconds, and are easy to run on a GPU: each tree is just a handful of comparisons.

```
            is distance-to-this-group / distance-to-nearest-group > 1.25 ?
                    /  yes                         \  no
      is the round-1 10th-best distance          is this group big?
      smaller than this group's distance?          /        \
          /         \                           1.6        0.9      ← leaves: predicted
       0.05         0.4                                                neighbours
   (one small tree; the model adds up 150 of these)
```

### 10.5 The 26 clues (features)

The features describe three things. You don't need to remember them all; the intuition column is what
matters.

| Group | How many | Examples | Intuition |
|---|---|---|---|
| **About the question** | 16 | distances to the 2nd–9th nearest centroid divided by the distance to the nearest one; the best and 10th-best distance found in round 1; how many centroids are closer than that 10th-best distance; how many vectors round 1 scanned | Is the question deep inside one topic (easy), or between several topics (hard)? Did round 1 already find very close passages? |
| **About this question and this group** | 6 | the group's rank (3rd, 4th …); its distance relative to the nearest group and to round 1's 10th-best result; its size | How promising is *this* group for *this* question? |
| **About the group itself** | 4 | how spread out the group is (its 90th-percentile radius); the distance from the question to the nearest of **8 sub-centroids** inside the group | A group's centre can be far away while one corner of it is close. Sub-centroids (a small k-means *inside* each group, computed once when the index is built) catch that |

The group-level features were the step that turned the idea from "not worth it" into a clear win in our early
simulation (Section 10.9).

### 10.6 The cost rule: turning predictions into a budget

For each question, the GPU walks along its ranked candidate groups and keeps a running score:

```
score after scanning t more groups  =  (predicted neighbours found so far)
                                     −  λ × (vectors scanned so far)
```

The budget *m* is the point where this score is **highest**. After that, each extra group costs more (in
vectors scanned) than it is expected to give back (in true neighbours).

```
score
  ▲            peak → stop here (budget m = 7)
  │          ●●●
  │       ●●     ●●
  │     ●           ●●●
  │   ●                 ●●●●
  │ ●                       ●●●●●●     (adding groups no longer pays off)
  └───────────────────────────────────▶ groups scanned
    2   3   4   5   6   7   8  …
```

- **λ** ("lambda") is the **price of one vector**. It is the single knob of adaptive IVF, just as nprobe is
  the knob of normal IVF.
  - **High λ** (vectors are expensive): stop early, very fast, lower recall.
  - **Low λ** (vectors are cheap): scan more, slower, higher recall.
- The model is saved with a default λ that gives recall of about 0.95; the dashboard's *Effort* slider moves λ
  up and down from there.
- Finding the peak is a **cumulative sum followed by an argmax** per question: no sorting, very cheap on a GPU.
- **With perfect predictions this rule is optimal:** it spends the vector budget where it buys the most
  neighbours. In simulation, perfect predictions matched the best possible allocation (10,446 vs 10,174
  vectors per question).

**Why predict neighbours per group instead of the number of groups directly?** Predicting "this question
needs 23 groups" forces every question to chase its *farthest* true neighbour, even when that one neighbour
sits in group 50 and costs a fortune. The per-group prediction plus the price λ lets the rule **give up an
expensive far-away neighbour on one question and spend that effort on another question where it buys more**.
In simulation this was worth a lot: the "predict nprobe" approach saved 16–22% of the vectors, the per-group
approach 25–28%.

### 10.7 Why it runs on the GPU, and the fused policy kernel

Previous research on adaptive search runs on **CPUs** and decides one query at a time. On a GPU, two new
problems appear:

1. **The decision must not slow the pipeline down.** Sending data back to the CPU, running a Python model and
   sending the answer back would cost more than it saves.
2. **Different questions now have different amounts of work in the same batch.** If that unevenness left SMs
   idle, the savings would be lost.

**Problem 1 → one fused policy kernel** (`kernels/adaptive_policy.cu`). One GPU block of 64 threads handles one
question:

```
block for one question (64 threads)
 1. load the question and its 64 centroid distances into shared memory
 2. one warp per candidate group: distance to its 8 sub-centroids (warp-shuffle sum)
 3. compute the 26 features
 4. every thread walks all 150 trees for its own candidate group → predicted neighbours
 5. thread 0: running score (prefix sum) → peak → budget m
```

The first version used about 20 separate small GPU programs. Fusing them into one made the policy step
**5.4× faster for one question (3.9 → 0.72 ms)** and **8.4× faster for 4,096 questions (44.6 → 5.3 ms)**.

**Problem 2 → reuse the chunked scan unchanged.** Round 2 needs a different number of groups per question. We
build a table of 64 group slots per question and write **−1** in every slot the question should *not* scan:

```
question A (budget 5):   [g12 g40 g7  g3  g88 −1  −1  −1  … −1 ]
question B (budget 9):   [g40 g2  g19 g7  g55 g61 g9  g70 g31 −1 …]
question C (budget 3):   [g5  g11 g90 −1  −1  … −1 ]
```

The chunked scan from Contribution B simply produces **zero work items** for −1 slots. So per-question budgets
need **no change at all to the scan kernels**. A test proves that giving every question the same budget *m*
returns exactly the same results as normal IVF with `nprobe = m`.

### 10.8 Making sure the explanation is honest

The dashboard's **Try adaptive search** tab shows the decision for your own question. To make sure it shows
the *real* decision and not a re-creation, it computes the decision twice: once through a step-by-step path
it can display (features → trees → cost rule), and once through the real fused GPU kernel. It checks that
both give the same budget and shows "✓ same decision as the GPU kernel" (or a warning in the rare case of a
floating-point tie). On Kaggle a test checks this on 512 test questions.

It also shows the **oracle**: the shortest run of nearest groups that contains all 10 true neighbours, computed
with exact search. This tells you how close the model came to the ideal.

### 10.9 How we got here: the go/no-go simulation

Before writing any CUDA for Contribution C, we simulated the idea on the CPU with SIFT1M and set a pass mark in
advance: **at least 25% fewer vectors than normal IVF at recall 0.95**.

| Policy | Vectors saved vs normal IVF at recall 0.95 |
|---|---|
| Predict nprobe per question (first idea) | 16–22% (fails the pass mark) |
| **Predict neighbours per group + cost rule + group features** | **25–26%** (25–28% at recall 0.98): **GO** |
| Oracle (perfect knowledge, the ceiling) | 54% |
| No-ML rule (keep scanning while the next centroid is within τ × the current 10th-best distance) | The learned policy scans 32–45% fewer vectors than this |

The gap to the oracle (25% vs 54%) is prediction quality, not the cost rule: with perfect predictions the rule
reaches the oracle.

### 10.10 Results on the GPU

All comparisons are at **equal recall**: we measure the adaptive engine at some recall, then compute the speed
normal IVF and FAISS would need for **exactly that recall** by interpolating between their measured settings.
(Comparing against "the fastest normal IVF setting that reaches ≥ 0.95" would be unfair to normal IVF, because
its nprobe steps can overshoot to 0.97; that unfair version would have shown +39% on SIFT1M instead of +22%.)

**Wikipedia corpus** (100k passages, 384-d, nlist 256; 4,096 SQuAD test questions in one batch):

| Recall (adaptive) | Adaptive q/s | Normal IVF q/s | Speed-up | Vectors saved | vs FAISS IVF |
|---|---|---|---|---|---|
| 0.905 | 23,327 | 17,552 | **1.33×** | 30% | 1.71× |
| **0.956** | **11,157** | **7,424** | **1.50×** | **30%** | **1.53×** |
| 0.980 | 4,851 | 4,453 | 1.09× | 10% | 0.78× (FAISS wins) |

**SIFT1M** (1M vectors, 128-d, nlist 1024; 4,096 queries):

| Recall (adaptive) | Adaptive q/s | Normal IVF q/s | Speed-up | Vectors saved | vs FAISS IVF |
|---|---|---|---|---|---|
| 0.920 | 30,195 | 25,897 | 1.17× | 20% | 0.96× |
| **0.952** | **22,855** | **18,726** | **1.22×** | **22%** | **1.07×** |
| 0.984 | 14,279 | 10,456 | 1.37× | 28% | 1.22× |

What these tables say:

- **It wins clearly in the middle range of recall**: adaptive IVF is the fastest engine (beating normal IVF
  *and* FAISS) for recall 0.81–0.97 on the corpus and 0.95–0.99 on SIFT1M.
- **The gain is bigger on real questions** (1.50×) than on SIFT1M (1.22×), because real questions vary more in
  difficulty, so there is more to save.
- **Learning matters:** the no-ML distance rule is *slower* than plain IVF almost everywhere.

**Where the time goes in one call** (milliseconds):

| Data, batch | Coarse | Round 1 | Policy (fused) | Round 2 | Merge |
|---|---|---|---|---|---|
| Corpus, 1 question | 0.30 | 0.24 | **1.02** | 0.34 | 0.19 |
| Corpus, 4,096 questions | 7.9 | 25.7 | **11.2** | 303 | 0.11 |
| SIFT1M, 1 question | 0.25 | 0.24 | **0.72** | 0.28 | 0.32 |
| SIFT1M, 4,096 questions | 5.7 | 20.8 | **5.3** | 147 | 0.06 |

For a big batch the model costs about 3% of the call and saves much more in round 2. For a single question the
model is the largest step. That leads to the main limitation.

### 10.11 The honest limit, and how the router turns it into a feature

**For one question at a time, adaptive IVF is slower** (about 1.5–1.8 ms vs 0.4–0.7 ms for normal IVF),
because the model's ~1 ms is a fixed cost. With one question there is only one GPU block for the model, so
39 of the 40 SMs wait. At 16 questions per batch it is still 0.6–0.9× of normal IVF.

So which engine should a system use? **It depends on how many questions arrive together.** The **router**
answers that from measurements, not guesswork:

1. `python -m bench.router_sweep` measures both engines (normal IVF at a setting with *equal or better* recall,
   so the comparison never favours ours) at batch sizes 1, 4, 8, 16 … 4,096.
2. The router picks the faster engine at each batch size, considering only engines that reach the recall
   target (0.95).
3. The **crossover** is the batch size from which adaptive IVF wins.

```
questions per second
  ▲                                       ●━━━━● adaptive IVF
  │                            ●━━━━━━━━━●
  │                   ●━━━━━━━●━━━━━━━━━━━━━━━━○ normal IVF
  │          ○━━━━━━━○
  │    ○━━━━━○       ●
  │ ○━○      ●
  │   ●
  └──────────────────┬─────────────────────────▶ questions arriving together
     1    4   16     crossover     256   1024  4096
     ◀ normal IVF ▶  │  ◀────── adaptive IVF ──────▶
```

The dashboard's **Many users** tab lets you choose 1 to 4,096 users and watch the router switch engines.

### 10.12 A finding we did not expect: stragglers

We expected that giving questions different budgets would create very uneven GPU blocks in round 2, and that
the chunked scan would fix it. Chunking does even out the blocks (biggest block 2.2× → 1.2× the average), but
**round 2 is not faster** (4.25 vs 4.33 ms on the corpus, batch 64). With thousands of small blocks, the GPU's
own block scheduler already keeps 95–99% of the SMs busy. This is reported as a finding: software load
balancing pays off for skewed list sizes (Contribution B), not for uneven per-question budgets.

### 10.13 What is new (the novelty), stated carefully

Adaptive, per-query search effort is an active research area, and we do not claim to have invented it. Related
work we build on and compare with:

| Work | What it does | Runs on |
|---|---|---|
| Li et al., SIGMOD 2020 | Learned early termination with gradient-boosted trees | CPU |
| DARTH, SIGMOD 2026 | Stops each query when a predicted recall target is reached | CPU |
| QASP, IEEE ICDE 2027 | Predicts each query's recall curve over partitions | CPU (96 cores) |
| Quake, OSDI 2025 | Adaptive partition scanning in an updatable index | CPU |
| CLIP, SieveIVF (2026) | Geometric pruning of lists | CPU |

**What WarpRAG adds:**

1. **The decision runs inside the GPU search**, in one fused kernel, with no trip back to the CPU.
2. **Uneven per-question work in a GPU batch**, handled by the existing chunked scan through the −1 mask, and
   measured block by block.
3. **A per-group gain model with a one-knob cost rule**, which the simulation showed beats predicting the
   number of groups (QASP reaches a similar conclusion on CPU).
4. **A measured router** that uses adaptive IVF only where it wins.

The safe way to say it: *"We found no prior GPU IVF that adapts the search effort per query."*

---

## 11. How we measure: metrics and baselines

### 11.1 Metrics

| Metric | What it means | Better is |
|---|---|---|
| **recall@10** | Fraction of the true 10 nearest found (Section 2.3) | Higher |
| **Throughput (q/s)** | Questions answered per second when many arrive together in a batch | Higher |
| **Latency (p50, p99)** | Time for one call; p50 = typical (median), p99 = the slow 1% | Lower |
| **Vectors scanned** | How many passage vectors were compared per question: the real "work" | Lower |
| **Speed-up at equal recall** | Our q/s divided by a baseline's q/s *at exactly the same recall* (interpolated) | Higher |
| **SMs busy, tail** | From the per-block SM timeline: share of SMs working, share of time waiting for the last blocks | Higher / lower |
| **GB/s, GFLOP/s** | Memory bandwidth and arithmetic rate, compared with the T4's limits (roofline) | Closer to the limit |

### 11.2 Baselines (what we compare against)

| Baseline | Name in the code | Why it is there |
|---|---|---|
| **NumPy on the CPU** | `numpy-flat-cpu` | The plain starting point: exact search on the CPU |
| **FAISS on the CPU** | `faiss-flat-cpu` | The best widely used CPU library (4 cores) |
| **PyTorch on the GPU** | `torch-flat-gpu` | "Just use a matrix multiply on the GPU": the simplest GPU approach |
| **FAISS Flat on the GPU** | `faiss-flat-gpu` | Industry-standard exact GPU search |
| **FAISS IVF on the GPU** | `faiss-ivf-gpu` | Industry-standard IVF, same `nlist`: the main rival for B and C |
| **Our own earlier engines** | `warprag-twostep`, `warprag-ivf` | Each contribution is measured against the previous one |
| **Normal IVF at fixed nprobe** | `warprag-ivf-chunked` | The direct baseline for adaptive IVF: same index, same scan, only the budget differs |
| **No-ML distance rule** | `RatioRule` | Shows whether the learning matters |
| **Oracle** | (simulation) | The best possible: the ceiling for adaptive IVF |

---

## 12. Results, engine by engine

| Engine | Type | Headline result (T4) |
|---|---|---|
| `warprag-twostep` | Exact | Correct (recall 1.0); the reference for the fused kernel |
| `warprag-fused` (**A**) | Exact | **2.85× faster** than two-step for one question; ~14.5× the best CPU exact search (FAISS, 4 cores) at large batches; libraries win for huge batches |
| `warprag-ivf` | IVF | Recall within ±0.003 of FAISS IVF; 0.85× its throughput; **0.24 ms per question with a CUDA Graph, 25% faster than FAISS (0.32 ms)**; at 10M vectors IVF is ~18× faster than exact search |
| `warprag-ivf-chunked` (**B**) | IVF | SMs busy **90% → 99%**, tail **16% → 9%** on a skewed index |
| `warprag-ivf-adaptive` (**C**) | Adaptive IVF | **1.50× normal IVF, 30% fewer vectors, 1.53× FAISS** at recall 0.956 on real questions (batch 4,096); 1.22× on SIFT1M; slower for single questions, which the router handles |

---

## 13. The dashboard: what it is and how to use it

### 13.1 What it is

The **WarpRAG Performance Lab** is a web app built with **Gradio** (a Python library for web interfaces) and
**Plotly** (charts). It runs on the Kaggle T4 and gives a public link (`…gradio.live`) you can open in any
browser. Everything you click runs **live on the GPU**: your question, your settings, real measurements.

The animated panels are drawn by a small JavaScript layer (`app/static/warprag.js`) that **replays the real
data** of the GPU call that just ran. When the real event is faster than the eye (a 2 ms search), the panel
says so: "slow-motion replay of a 1.7 ms GPU decision". The numbers are measured; only the motion is slowed
down.

### 13.2 The seven tabs

| Tab | What you do | What you see |
|---|---|---|
| **Ask WarpRAG** | Type or click a question; pick an engine; press Ask | A pipeline panel that lights up stage by stage (embed → GPU search → answer) with real timings; passages with ✓ (also found by exact search) and the IVF group they came from; the answer writing itself word by word with citations [1][2]; a time-split bar showing how small the search slice is (Amdahl) |
| **Try adaptive search** | Type any question; press *Explain the search*; drag the *Effort* (λ) slider | **The main demo of Contribution C.** Left: a slow-motion replay of the GPU's decision: round-1 groups, predicted-neighbour bars growing, the cost curve finding its peak (the budget), round-2 groups filling, the true neighbours (◆), the oracle, and "vectors scanned" counting down vs normal IVF. Right: a **map** of the 256 groups as islands where your question lands as a ★ and its groups light up. Cards: vectors saved, groups scanned, recall vs normal IVF, single-question latency |
| **Your documents** | Ask a preloaded book library, or upload a PDF/TXT | Answers with **book and page** citations, from exact GPU search over your own documents (separate from Wikipedia) |
| **Benchmark race** | Press *Throughput race* or *Latency race* | All engines answer the same questions live; bars grow in as each finishes; the winner gets a 🏆 |
| **Inside the GPU** | Pick data and index; press *Show timeline*; drag the scrub bar | The **real per-block SM clocks** played back: 40 lanes fill with blocks, naive vs chunked race to their finish lines, the idle tail is shaded |
| **Adaptive IVF** | Switch dataset and batch size; drag λ | The saved equal-recall results (cards, table, recall-vs-speed curve), lists per question, time per stage, round-2 SM playback. Switch batch to 16 to see the honest small-batch loss |
| **Many users (router)** | Pick 1 to 4,096 users; let the router decide or force an engine; optionally add your own question | Dots (users) walk to a router gate that **flips** to the engine it picks, wait in the GPU for the measured batch time, and leave answered; both engines' times race underneath; a toast announces when the router switches |

Above the tabs, the **System check** panel shows the warm-up checklist (GPU memory, engines ready, model
loaded, router crossover, map built, offline backup).

### 13.3 How to run it

On Kaggle (GPU T4, Internet on, Persistence "Files only"), using `notebooks/kaggle_runner.ipynb` on the
`adaptive-ivf` branch:

1. **Setup cells:** clone the code and install the packages.
2. **RAG vertical slice cell:** builds and embeds the 100k passages (once; persistence keeps them).
3. **`python -m rag.queries`:** the SQuAD test questions used by the explorer and the router (once).
4. **Last section, "Live demo (presentation day)":** optional book library → router sweep (~1 min) → snapshot
   (~5 min, the offline backup) → **start the dashboard**.
5. The dashboard **warms up** first (builds every index, compiles the kernels, loads the models, lays out the
   map) and prints a checklist; then open the `gradio.live` link it prints.

**Offline backup** (no GPU, e.g. on a laptop): `python -m app.dashboard --offline` replays the recorded
snapshot (`results/demo/`) and the saved results.

The full presentation script, with what to click and what to point at in each tab, is in
[live_demo_guide.md](live_demo_guide.md).

---

## 14. How everything fits together (code map)

```mermaid
flowchart TB
    subgraph Kernels["CUDA kernels (kernels/*.cu)"]
        K1["distance + top-k (two-step)"]
        K2["fused distance + top-k (A)"]
        K3["k-means, IVF build, naive scan"]
        K4["chunked scan + work items (B)"]
        K5["adaptive policy + tree kernel (C)"]
    end
    subgraph Engines["Search engines (engine/*.py)"]
        E1["brute.py · fused.py"]
        E2["ivf.py"]
        E3["adaptive.py"]
    end
    subgraph App["Application"]
        R["rag/: corpus, embeddings, pipeline,<br/>LLM, SQuAD questions, book library"]
        B["bench/: benchmarks, training,<br/>router sweep, plots"]
        D["app/: dashboard, live lab, router,<br/>explain, semantic map, animated widgets"]
    end
    Kernels --> Engines
    Engines --> R
    Engines --> B
    R --> D
    B --> D
```

| Folder | What lives there |
|---|---|
| `kernels/` | The CUDA C++ code: distances, top-k, fused search, k-means, IVF scans, work lists, the adaptive policy and tree kernels |
| `engine/` | Python wrappers (CuPy) that launch the kernels: `CudaBruteForce`, `CudaFusedBruteForce`, `CudaIVF`, `AdaptiveIVF` |
| `baselines/` | NumPy, PyTorch and FAISS engines with the same interface, for fair comparison |
| `bench/` | Benchmarks, the go/no-go simulation, model training, the router sweep, figures |
| `rag/` | Building the corpus, embeddings, the RAG pipeline, the language model, SQuAD questions, the book library |
| `app/` | The dashboard (`dashboard.py`), the live GPU lab (`live.py`), router, explanation, semantic map, warm-up, snapshot, animated widgets |
| `results/` | Saved measurements (CSV), trained models and figures |
| `tests/` | CPU tests (run anywhere) and GPU tests (run on Kaggle) |
| `docs/` | This file, the Contribution C write-up, the literature review and defence guide, the demo guide |

---

## 15. Honest limits

1. **Single questions:** adaptive IVF is slower for one question at a time (the model's ~1 ms). The router
   uses normal IVF there.
2. **Very high recall:** above about 0.97 recall on the corpus, almost every question needs almost every
   group, so there is little to save, and FAISS's scan is faster.
3. **The model is per index:** it is trained for one IVF index (its groups and their sizes). A new index needs
   retraining (about 11 seconds plus label generation).
4. **One host synchronisation remains:** the number of round-2 work items is read back to size the GPU launch,
   so the adaptive path cannot yet be recorded as a CUDA Graph.
5. **Scale of evaluation:** two datasets (100k and 1M vectors) on one GPU model (T4); no billion-scale test,
   and recall is reported as an average and as distributions, not as a per-question guarantee.
6. **Answer quality:** the 0.5B language model is fine for factual questions but weak at long reasoning; the
   project is about search, not the writer.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| **ANN** | Approximate nearest-neighbour search: faster search that may miss a few true neighbours |
| **Amdahl's law** | Speeding up one part of a task only helps as much as that part's share of the total time |
| **Batch** | Several questions processed together in one GPU call |
| **Block** | A team of GPU threads that runs on one SM and shares fast memory |
| **Centroid** | The centre point of a group of vectors, found by k-means |
| **Chunk / work item** | A fixed-size piece of a list, the unit of work in the chunked scan |
| **Cosine similarity** | Similarity of two vectors' directions; for unit vectors it ranks the same as L2 distance |
| **Cost rule** | Keep scanning groups while predicted neighbours − λ × vectors is still rising |
| **Crossover** | The batch size from which adaptive IVF is faster than normal IVF |
| **CUDA** | NVIDIA's language and toolkit for GPU programming |
| **CUDA Graph** | A recorded sequence of GPU launches that can be replayed with one call |
| **Embedding / vector** | A list of numbers representing the meaning of a text (384 numbers with MiniLM) |
| **Equal-recall comparison** | Comparing speeds at exactly the same recall, by interpolating between measured settings |
| **Exact / flat / brute-force search** | Comparing the question with every vector |
| **Feature** | One input number to the model (26 per question–group pair) |
| **FAISS** | Meta's widely used vector-search library (CPU and GPU) |
| **Fused kernel** | One GPU program doing several steps (here: distances and top-k) without writing intermediate results |
| **Gradient-boosted trees** | Many small decision trees trained one after another, each correcting the previous ones |
| **IVF** | Inverted File Index: vectors grouped by k-means; search scans only the nearest groups |
| **k-means** | A clustering method that finds `nlist` centres and assigns every vector to the nearest |
| **Kernel** | A function that runs on the GPU |
| **λ (lambda)** | The price of one vector in the cost rule; adaptive IVF's single knob |
| **LLM** | Large language model; here Qwen2.5-0.5B-Instruct writes the answers |
| **List / group / cluster / partition** | The vectors belonging to one centroid |
| **MiniLM** | The small neural network that turns text into 384-number embeddings |
| **nlist** | Number of groups in the IVF index (256 for the corpus, 1,024 for SIFT1M) |
| **nprobe** | Number of nearest groups normal IVF scans for every question |
| **Oracle** | The ideal budget computed with exact search: the shortest run of nearest groups holding all true neighbours |
| **p50 / p99** | The median and the 99th-percentile latency |
| **Prefix sum** | A running total computed in parallel; used to lay out work items and to find the cost rule's peak |
| **q/s** | Questions (queries) per second: throughput |
| **RAG** | Retrieval-Augmented Generation: search first, then let a language model answer from the results |
| **Recall@10** | Share of the true 10 nearest neighbours that a search found |
| **Router** | Picks normal or adaptive IVF per batch size from measurements |
| **Round 1 / round 2** | Adaptive IVF's two search passes: a quick look at 2 groups, then the per-question budget |
| **Shared memory** | Small, fast memory shared by the threads of one block |
| **SIFT1M** | A standard 1M-vector benchmark dataset with known nearest neighbours |
| **SM** | Streaming Multiprocessor; a T4 has 40 |
| **SQuAD** | A public dataset of questions about Wikipedia articles; our real test questions |
| **Sub-centroids** | 8 small centres inside each group, used as features ("is one corner of this group close?") |
| **Tail** | Time at the end of a GPU kernel when most SMs are idle, waiting for the last blocks |
| **Tiling** | Loading a tile of data into shared memory once and reusing it many times |
| **Top-k** | The k best (closest) results |
| **Warp** | 32 GPU threads that execute together; they can exchange values with fast shuffles |
| **Warp-select** | Keeping a small sorted top-k list in a warp's registers |
