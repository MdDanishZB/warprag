"""Answer a question from retrieved passages: a language model writes, the search engine is the project.

Two writers with the same interface, answer(question, passages) -> (text, ms) and answer_stream(...) -> pieces:
    Generator        Qwen2.5-0.5B-Instruct, local, FP16 on the GPU (fits next to the index on a T4)
    GeminiGenerator  Google's Gemini through the Gemini API (key in GEMINI_API_KEY or GOOGLE_API_KEY); runs on
                     Google's servers, so the T4 stays free for search; the questions and retrieved passages are
                     sent to Google
make_generator("auto" | "gemini" | "qwen") picks one ("auto": Gemini when a key is set, else Qwen), optionally
wrapped in FallbackGenerator so an API failure never leaves the demo without an answer.
"""
from __future__ import annotations

import time

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = ("You answer questions using only the numbered passages provided. "
                 "If the passages do not contain the answer, say you don't know. "
                 "Keep the answer to a few sentences and cite passage numbers like [2].")


def user_message(question: str, passages: list[dict]) -> str:
    """The numbered passages and the question (the same for every writer)."""
    context = "\n\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(passages))
    return f"Passages:\n{context}\n\nQuestion: {question}"


class Generator:
    kind = "local"

    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 200):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.name = f"{model_name.split('/')[-1]} (local GPU)"

    def build_messages(self, question: str, passages: list[dict]) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(question, passages)}]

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

    def answer_stream(self, question: str, passages: list[dict]):
        """Yield the answer piece by piece as the model writes it (same prompt and greedy decoding as
        answer()). Generation runs in a thread feeding a TextIteratorStreamer; errors there are re-raised."""
        import threading

        import torch
        from transformers import TextIteratorStreamer

        prompt = self.tok.apply_chat_template(self.build_messages(question, passages),
                                              tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=120)
        failed: list[BaseException] = []

        def run():
            try:
                with torch.no_grad():
                    self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                        streamer=streamer)
            except BaseException as e:  # noqa: BLE001 - surfaced to the caller after the stream ends
                failed.append(e)
                streamer.end()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        for piece in streamer:
            if piece:
                yield piece
        t.join()
        if failed:
            raise failed[0]


# ---------------------------------------------------------------- Gemini through the Gemini API
GEMINI_MAIN_MODEL = "gemini-flash-latest"  # Google's rolling alias for the newest Gemini Flash: the main writer
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"
_SKIP = ("lite", "image", "tts", "audio", "live", "embedding", "exp", "preview", "native", "thinking", "robotics")


def gemini_key() -> str | None:
    import os
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None


def pick_gemini_model(models) -> str:
    """The newest stable 'flash' text model in a models.list() result (fast and cheap, good for RAG answers).
    Model names change over time, so the list from the API decides; GEMINI_FALLBACK_MODEL if nothing fits."""
    import re
    best = None
    for m in models:
        name = str(getattr(m, "name", m)).split("/")[-1]
        actions = getattr(m, "supported_actions", None)
        if actions is not None and "generateContent" not in actions:
            continue
        if "gemini" not in name or "flash" not in name or any(t in name for t in _SKIP):
            continue
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        key = (float(v.group(1)) if v else 0.0, -len(name))
        if best is None or key > best[0]:
            best = (key, name)
    return best[1] if best else GEMINI_FALLBACK_MODEL


class GeminiGenerator:
    """Answers with Gemini Flash through the API (google-genai SDK). The model is the `gemini-flash-latest` alias
    (Google keeps it on the newest Flash), unless --llm-model / WARPRAG_GEMINI_MODEL names another; if the alias
    is ever unavailable to this key, it switches once to the newest Flash the API lists. `client` is for tests."""
    kind = "api"

    def __init__(self, model: str | None = None, api_key: str | None = None, max_output_tokens: int = 1024,
                 client=None):
        import os
        if client is None:
            key = api_key or gemini_key()
            if not key:
                raise ValueError("no Gemini API key: set GEMINI_API_KEY (Kaggle: Add-ons -> Secrets)")
            from google import genai
            client = genai.Client(api_key=key)
        self.client = client
        self.model = model or os.environ.get("WARPRAG_GEMINI_MODEL") or GEMINI_MAIN_MODEL
        self.max_output_tokens = max_output_tokens
        self._switched = False

    @property
    def name(self) -> str:
        return f"Gemini Flash ({self.model}, API)" if "flash" in self.model else f"{self.model} (Gemini API)"

    def _model_missing(self, e: Exception) -> bool:
        """The chosen model does not exist for this key (switch to a listed Flash model once)."""
        msg = str(e).lower()
        return not self._switched and ("not found" in msg or "not_found" in msg or "404" in msg)

    def _switch(self, e: Exception) -> None:
        old = self.model
        self._switched = True
        self.model = self._newest_flash()
        print(f"Gemini model {old} unavailable ({type(e).__name__}); using {self.model}")

    def _newest_flash(self) -> str:
        try:
            return pick_gemini_model(self.client.models.list())
        except Exception as e:  # noqa: BLE001 - listing is a convenience; the fallback name still works
            print(f"could not list Gemini models ({type(e).__name__}: {e}); using {GEMINI_FALLBACK_MODEL}")
            return GEMINI_FALLBACK_MODEL

    def _config(self):
        try:
            from google.genai import types
            return types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.0,
                                               max_output_tokens=self.max_output_tokens)
        except ImportError:  # tests with a fake client
            return {"system_instruction": SYSTEM_PROMPT, "temperature": 0.0,
                    "max_output_tokens": self.max_output_tokens}

    def answer(self, question: str, passages: list[dict]) -> tuple[str, float]:
        t0 = time.perf_counter()
        try:
            r = self.client.models.generate_content(model=self.model, contents=user_message(question, passages),
                                                    config=self._config())
        except Exception as e:  # noqa: BLE001
            if not self._model_missing(e):
                raise
            self._switch(e)
            r = self.client.models.generate_content(model=self.model, contents=user_message(question, passages),
                                                    config=self._config())
        return (getattr(r, "text", None) or "").strip(), (time.perf_counter() - t0) * 1e3

    def answer_stream(self, question: str, passages: list[dict]):
        def run():
            for chunk in self.client.models.generate_content_stream(
                    model=self.model, contents=user_message(question, passages), config=self._config()):
                piece = getattr(chunk, "text", None)
                if piece:
                    yield piece
        started = False
        try:
            for piece in run():
                started = True
                yield piece
        except Exception as e:  # noqa: BLE001
            if started or not self._model_missing(e):
                raise
            self._switch(e)
            yield from run()


# ---------------------------------------------------------------- never leave the demo without an answer
class FallbackGenerator:
    """Use `primary`; if it fails (network, quota, safety block), answer with `fallback` (if any) and say so."""

    def __init__(self, primary, fallback=None):
        self.primary, self.fallback = primary, fallback
        self.kind = primary.kind
        self.last_error = None

    @property
    def name(self) -> str:
        return self.primary.name + (f", backup {self.fallback.name}" if self.fallback else "")

    def _note(self, e) -> str:
        self.last_error = f"{type(e).__name__}: {str(e)[:160]}"
        print(f"answer writer failed ({self.last_error})")
        return (f"(The answer service failed: {self.last_error}. The passages below are still the search result.)")

    def answer(self, question: str, passages: list[dict]) -> tuple[str, float]:
        try:
            return self.primary.answer(question, passages)
        except Exception as e:  # noqa: BLE001
            note = self._note(e)
            if self.fallback is None:
                return note, 0.0
            text, ms = self.fallback.answer(question, passages)
            return f"{text} (written by the backup model: {self.fallback.name})", ms

    def answer_stream(self, question: str, passages: list[dict]):
        started = False
        try:
            for piece in self.primary.answer_stream(question, passages):
                started = True
                yield piece
        except Exception as e:  # noqa: BLE001
            note = self._note(e)
            if started:
                yield " … (answer interrupted)"
            elif self.fallback is not None:
                yield from self.fallback.answer_stream(question, passages)
                yield f" (written by the backup model: {self.fallback.name})"
            else:
                yield note


def make_generator(kind: str = "auto", model: str | None = None, backup: bool = False):
    """'gemini' (API), 'qwen' (local GPU) or 'auto' (Gemini if a key is set, else Qwen). With backup=True,
    Gemini gets the local model as a fallback (it costs GPU memory, so it is loaded only when asked for)."""
    if kind not in ("auto", "gemini", "qwen"):
        raise ValueError("llm must be auto, gemini or qwen")
    if kind == "auto":
        kind = "gemini" if gemini_key() else "qwen"
    if kind == "qwen":
        return Generator(model or DEFAULT_MODEL)
    try:
        gem = GeminiGenerator(model)
    except Exception as e:  # noqa: BLE001 - no key or no SDK: say so and keep the demo working
        print(f"Gemini unavailable ({type(e).__name__}: {e}); using the local model")
        return Generator(DEFAULT_MODEL)
    return FallbackGenerator(gem, Generator(DEFAULT_MODEL) if backup else None)
