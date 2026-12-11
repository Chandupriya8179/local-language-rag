"""Step 3 of RAG: write the answer from the retrieved chunks.

* ExtractiveGenerator - default. No model needed. It copies the most relevant
  sentences from the documents, so it can never invent facts.
* HFGenerator         - optional small local LLM (transformers). Writes more
  natural answers, but can hallucinate, which is why evaluate.py measures
  faithfulness.
* OllamaGenerator     - optional, talks to a local Ollama server (no extra packages).
"""

from __future__ import annotations

import json
import urllib.request

from .config import HF_LLM, LANG_NAMES, tokens
from .ingest import Chunk, split_sentences

PROMPT = (
    "You are a helpful assistant for Indian citizens. Answer the question using ONLY "
    "the context below. If the context does not contain the answer, say you do not know. "
    "Reply in {language}. Keep it short and include exact numbers from the context.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)


def build_prompt(question: str, chunks: list[Chunk], lang: str) -> str:
    context = "\n".join(f"- {c.text}" for c in chunks)
    return PROMPT.format(language=LANG_NAMES.get(lang, "English"), context=context, question=question)


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, chunks: list[Chunk], lang: str) -> str:
        q_tokens = set(tokens(question))
        best = chunks[0]
        sentences = split_sentences(best.text)
        # Always keep the first sentence (it names the scheme); add the best-matching others.
        scored = sorted(
            range(1, len(sentences)),
            key=lambda i: -len(q_tokens & set(tokens(sentences[i]))),
        )
        keep = {0, *scored[: self.max_sentences - 1]}
        return " ".join(sentences[i] for i in sorted(keep))


class HFGenerator:
    name = "hf"

    def __init__(self, model_name: str = HF_LLM, max_new_tokens: int = 200):
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("pip install transformers torch accelerate") from exc
        self.pipe = pipeline("text-generation", model=model_name, device_map="auto")
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, chunks: list[Chunk], lang: str) -> str:
        messages = [{"role": "user", "content": build_prompt(question, chunks, lang)}]
        out = self.pipe(messages, max_new_tokens=self.max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()


class OllamaGenerator:
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:3b", url: str = "http://localhost:11434/api/generate"):
        self.model, self.url = model, url

    def generate(self, question: str, chunks: list[Chunk], lang: str) -> str:
        body = json.dumps(
            {"model": self.model, "prompt": build_prompt(question, chunks, lang), "stream": False}
        ).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())["response"].strip()


def build_generator(kind: str):
    kind = kind.lower()
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind == "hf":
        return HFGenerator()
    if kind == "ollama":
        return OllamaGenerator()
    raise ValueError("generator must be one of: extractive, hf, ollama")
