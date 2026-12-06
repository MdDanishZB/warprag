"""Answer a question from retrieved passages with a small instruct LLM (FP16 on the GPU).

The LLM is only the demo; the search engine is the project. Qwen2.5-0.5B-Instruct
fits next to the index on a T4; pass model_name for the 1.5B model if memory allows.
"""
from __future__ import annotations

import time

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = ("You answer questions using only the numbered passages provided. "
                 "If the passages do not contain the answer, say you don't know. "
                 "Keep the answer to a few sentences and cite passage numbers like [2].")


class Generator:
    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 200):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def build_messages(self, question: str, passages: list[dict]) -> list[dict]:
        context = "\n\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(passages))
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]

    def answer(self, question: str, passages: list[dict]) -> tuple[str, float]:
        """Returns (answer text, generation time in ms)."""
        import torch

        prompt = self.tok.apply_chat_template(self.build_messages(question, passages),
                                              tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        text = self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.strip(), ms
