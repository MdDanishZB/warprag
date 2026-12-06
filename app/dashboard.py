"""WarpRAG Performance Lab (Gradio).

    python -m app.dashboard --share            # public link (needed on Kaggle)
    python -m app.dashboard --share --no-llm   # retrieval only, saves GPU memory

Phase 0 has the Chatbot tab running on PyTorch brute force / FAISS, plus a
Results tab that shows the benchmark figures drawn from saved CSVs (no GPU
needed). Phase 6 adds the benchmark race, SM timeline, quality slider and
scale tabs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import paths  # noqa: E402
from bench.plots import FIGURES  # noqa: E402


def _passages_md(passages: list[dict]) -> str:
    if not passages:
        return "_No passages retrieved._"
    lines = []
    for i, p in enumerate(passages, 1):
        lines.append(f"**[{i}] {p['title']}**  ·  distance {p['distance']:.3f}\n\n{p['text']}\n")
    return "\n---\n".join(lines)


def _latency_rows(r: dict) -> list[list]:
    return [["embed question", round(r["embed_ms"], 2)],
            ["vector search", round(r["search_ms"], 3)],
            ["generate answer", round(r["generate_ms"], 1)],
            ["total", round(r["total_ms"], 1)]]


def build_app(rag, dataset: str):
    import gradio as gr

    engines = rag.available_engines() if rag is not None else []

    with gr.Blocks(title="WarpRAG Performance Lab") as demo:
        gr.Markdown("# WarpRAG Performance Lab\nGPU vector search for retrieval-augmented generation.")

        with gr.Tab("1 · Chatbot"):
            if rag is None or not engines:
                reasons = "" if rag is None else "; ".join(f"{k}: {v}" for k, v in rag.engine_errors.items())
                gr.Markdown("Chatbot unavailable: build the corpus and embeddings first "
                            f"(`python -m rag.build_corpus`, `python -m rag.embed`). {reasons}")
            else:
                with gr.Row():
                    question = gr.Textbox(label="Question", scale=4,
                                          placeholder="e.g. What causes the seasons on Earth?")
                    engine = gr.Dropdown(engines, value=engines[0], label="Search engine", scale=2)
                    k = gr.Slider(1, 10, value=5, step=1, label="Passages (k)", scale=1)
                ask = gr.Button("Ask", variant="primary")
                answer = gr.Markdown(label="Answer")
                latency = gr.Dataframe(headers=["stage", "ms"], label="Latency breakdown",
                                       interactive=False)
                passages = gr.Markdown(label="Retrieved passages")

                def on_ask(q, eng, kk):
                    if not q.strip():
                        return "_Type a question._", [], ""
                    r = rag.ask(q, eng, int(kk))
                    return f"### Answer\n{r['answer']}", _latency_rows(r), _passages_md(r["passages"])

                ask.click(on_ask, [question, engine, k], [answer, latency, passages])
                question.submit(on_ask, [question, engine, k], [answer, latency, passages])

        with gr.Tab("Results"):
            gr.Markdown(f"Figures drawn from `results/{dataset}/*.csv` (run `python -m bench.run_bench` first).")
            res = paths.results_dir(dataset)
            for name, fn in FIGURES.items():
                fig = fn(res)
                if fig is None:
                    gr.Markdown(f"_{name}: no data yet._")
                else:
                    gr.Plot(fig, label=name)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--no-llm", action="store_true", help="retrieval only (no answer generation)")
    ap.add_argument("--plots-only", action="store_true", help="skip the chatbot (no GPU needed)")
    ap.add_argument("--dataset", default="sift1m", help="which results/<dataset> to plot")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    rag = None
    if not a.plots_only:
        try:
            from rag.pipeline import RAGPipeline
            rag = RAGPipeline(use_llm=not a.no_llm)
        except FileNotFoundError as e:
            print(f"Chatbot disabled: {e}")
    build_app(rag, a.dataset).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
