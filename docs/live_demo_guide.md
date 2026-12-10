# Live demo guide: running WarpRAG and presenting it

How to get the live dashboard running on a Kaggle T4, and a tab-by-tab script for the presentation. For
cross-questions, keep [adaptive_ivf_review_and_defence.md](adaptive_ivf_review_and_defence.md) open.

---

## Part 1: One-time setup (the day before, about 45 minutes)

### 1. Open the notebook on Kaggle

- *File → Import Notebook → GitHub*: `MdDanishZB/warprag`, branch `adaptive-ivf`, file
  `notebooks/kaggle_runner.ipynb`.
- In the right sidebar set:
  - **Accelerator:** GPU T4 x2
  - **Internet:** On
  - **Persistence:** Files only
- With persistence, the corpus, questions and library stay in `/kaggle/working` between sessions, so you
  only do this part once.

### 2. Run these cells in order

Skip all the other benchmark cells.

| Cell | What it does | Time |
|---|---|---|
| Setup 1: clone/pull | Gets the code on `adaptive-ivf` | ~1 min |
| Setup 2: pip install | FAISS, MiniLM, Gradio, PyMuPDF | ~2 min |
| **RAG vertical slice** | Builds the 100k Wikipedia passages, embeds them, answers one test question | ~10 min |
| **C3** (Contribution C on the corpus) | Embeds the SQuAD questions (needed by the explorer and the router), then retrains and re-benchmarks | ~15 min |

**C3 shortcut:** the trained model is already in the repo (`results/rag/adaptive_model.json`), so only
the SQuAD question files are missing. A new cell with just this line does the job in about 3 minutes:

```bash
python -m rag.queries
```

### 3. Run the notebook's last section, "Live demo (presentation day): run last", in order

1. **Your documents library** *(optional, ~1–3 min)*.
   - Attach your books as a Kaggle Dataset (*Add Input*).
   - Set `BOOKS = "/kaggle/input/<name>/*.pdf"` and run the cell.
2. **Router sweep** (~1 min). It prints the crossover, e.g. "adaptive IVF is faster from batch 64 on".
   Note that number down.
3. **Snapshot** (~5 min). This is the offline backup.
4. *(optional)* **Gemini API key:** add `GEMINI_API_KEY` under *Add-ons → Secrets* once and run the key cell,
   so Gemini writes the answers (never paste the key into a cell).
5. **Dashboard.** Use it for a full rehearsal (Part 3).

### 4. Save the backup to the repo

From Kaggle's Output panel, download `results/demo/` and `results/rag/router_sweep.csv` and copy them into
the repo. Then:

```bash
git add results/demo results/rag/router_sweep.csv
```

```bash
git commit -m "Offline demo snapshot and router sweep from the T4"
```

```bash
git push
```

---

## Part 2: On presentation day (start 15 minutes early)

1. **Open the Kaggle notebook** with the GPU on. Run **Setup 1** and **Setup 2**, then jump to **Start the
   live dashboard**. The corpus, questions and library are still there from the persisted session.
2. **Wait for the warm-up checklist**, about 1–2 minutes.
   - Every line should be ✓.
   - ⚠ for the library is fine if you did not build one.
   - The same table is in the dashboard's **System check** panel, with a Re-check button.
3. **Open the `https://….gradio.live` link.** Make the browser full screen at **1280 px wide or more**, so all
   7 tabs fit on one line.
4. **Click once through every tab** before the audience arrives.
   - Keep the Kaggle tab open: closing it or letting the session idle shuts the link down.
   - The link is public. Share it only with the examiners.

### If something breaks

- **First, restart the dashboard cell.** Warm-up runs again.
- **If it still fails, use the offline backup** on any laptop with the repo:

  ```bash
  pip install gradio plotly && python -m app.dashboard --offline
  ```

  It replays the recorded questions (Ask, explorer, races, timelines, router sweep). Your documents and
  free-text questions need the live GPU.
- **A live tab never crashes:** a failed GPU call shows a message saying to retry, restart, or use `--offline`.

---

## Part 3: The walkthrough (about 10 minutes; trims to 6)

| # | Tab | What to do | What to point at while it plays | What to say | Time |
|---|---|---|---|---|---|
| 0 | *(slide)* | — | — | "RAG = search + LLM. We built the search engine from scratch in CUDA and made it adapt to each question." | 0:30 |
| 1 | **Ask WarpRAG** | Click the chip "What causes the seasons on Earth?" (engine **WarpRAG fused**), then **Compare all engines** | The pipeline panel lighting up stage by stage; the passages arriving before the answer; the answer writing itself; the time split bar at the end | "Each stage's time is real. The GPU search is about 1 ms over 100,000 passages; the split bar shows it is a tiny slice next to the language model: Amdahl's law." | 1:00 |
| 2 | **Benchmark race** | Click **🏁 Throughput race** | Bars growing in as each engine finishes; the 🏆 at the end | "Same questions, every engine, live on this T4. GPU vs CPU is orders of magnitude; our fused kernel (Contribution A) wins for single queries." | 1:00 |
| 3 | **Inside the GPU** | Data **Live**, index **skewed**, **Show timeline**; drag the scrub bar back to the end of the naive run | 40 SM lanes filling; "SMs busy now"; the amber idle tail; "chunked finished … earlier" | "These are the real per-block clocks from the GPU, slowed down. Uneven lists leave SMs idle at the end; our chunked scan (Contribution B) keeps them busy." | 1:00 |
| 4 | **Try adaptive search** | Ask the examiner for a question (or click a chip), **Explain the search**; press ↻ Replay at ×0.5 if they want to follow it; then drag **Effort** | Left: round 1 → predicted bars → the cost curve finding its peak (the budget) → round 2 → true neighbours (◆) → the oracle → vectors counting down. Right: the question landing on the map and its groups lighting up | "The model predicts how many true neighbours each group holds; the cost rule keeps groups while they're worth their vectors. Diamonds are the truth from exact search. Far fewer **vectors** than normal IVF, and ✓ means this replay is the GPU kernel's actual decision." | 2:00 |
| 5 | **Adaptive IVF** | Show the cards at batch **4096**, then switch to **16** | The equal-recall cards and table | "Over 4,096 real questions: 1.50× normal IVF at the same recall, 30% fewer vectors, 1.53× FAISS. And honestly: at small batches it is slower, because the model costs about 1 ms." | 1:30 |
| 6 | **Many users (router)** | **1** user, then **64**, then **4096**; then **Force normal IVF** at 4096 | The router gate flipping (and the "🔀 Router switched" toast); the batch waiting in the GPU for its measured time; both engines' time bars racing | "That weakness becomes a design decision: the router measured the crossover. One user gets normal IVF, thousands get adaptive IVF. Force the other engine and you see it is slower." | 1:30 |
| 7 | **Your documents** *(if time)* | Ask the library something from your book | The page citations in the answer | "Same GPU search on our own books, with page citations. A few thousand passages need no index: exact search takes about 0.05 ms." | 1:00 |

Every animation replays real data from the GPU call that just ran. Where the real event is faster than the
eye, the panel says so ("slow-motion replay of a 1.7 ms GPU decision"). If asked, say exactly that: the
timing numbers are measured, the motion is a slowed-down replay.

**The 6-minute version:** tabs 1, 4, 5 and 6. Mention tabs 2 and 3 in one sentence each.

**What to emphasise: interactivity.** Every input the examiner changes makes the GPU run again and the
numbers change on screen:
- their own question;
- the effort slider;
- the number of users;
- forcing an engine.

Invite them to type their own question in tab 4.

### Before you walk in

- [ ] The warm-up checklist is all ✓ (System check panel).
- [ ] You know the router crossover from the System check panel.
- [ ] You have pre-tested 2–3 questions in *Try adaptive search* that show a clear "fewer groups" result.
  Short factual questions work well, e.g. "Who painted the Mona Lisa?".
- [ ] You have one library question the 0.5B model answers well.
- [ ] The browser is full screen and all 7 tabs are visible.
- [ ] The offline backup (`results/demo/`, `router_sweep.csv`) is committed, and a laptop can run `--offline`.
- [ ] [adaptive_ivf_review_and_defence.md](adaptive_ivf_review_and_defence.md) is open for cross-questions.

### Key numbers to remember

| Claim | Number | Where |
|---|---|---|
| Adaptive vs normal IVF, same recall (Wikipedia, batch 4096) | 1.50×, 30% fewer vectors | Adaptive IVF tab |
| Adaptive vs FAISS IVF, same recall | 1.53× | Adaptive IVF tab |
| Adaptive vs normal IVF on SIFT1M | 1.22× | Adaptive IVF tab (data: SIFT1M) |
| Model cost per call at batch 1 | about 1 ms; single queries get slower | Adaptive IVF tab, batch 16 |
| Router crossover | from the sweep (note it on the day) | Many users tab |
| Chunked scan | keeps all 40 SMs busy, idle tail halved on a skewed index | Inside the GPU tab |
