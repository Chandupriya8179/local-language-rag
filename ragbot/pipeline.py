"""Glue code: question in -> answer + sources out."""

from __future__ import annotations

from dataclasses import dataclass

from .config import DOCS_DIR, detect_language
from .generator import build_generator
from .ingest import Chunk, load_chunks
from .retriever import build_retriever


@dataclass
class Answer:
    question: str
    lang: str
    text: str
    sources: list[Chunk]
    scores: list[float]
    retrieved: list[Chunk]


class RagPipeline:
    def __init__(self, docs_dir: str = DOCS_DIR, retriever: str = "tfidf",
                 generator: str = "extractive", k: int = 3):
        self.chunks = load_chunks(docs_dir)
        self.retriever = build_retriever(retriever, self.chunks)
        self.generator = build_generator(generator)
        self.k = k

    def retrieve(self, question: str, k: int | None = None):
        return self.retriever.search(question, k or self.k)

    def ask(self, question: str, lang: str | None = None) -> Answer:
        lang = lang or detect_language(question)
        hits = self.retrieve(question)
        retrieved = [c for c, _ in hits]
        scores = [s for _, s in hits]

        # Answer from the user's own language when the same scheme exists in it.
        top_scheme = retrieved[0].scheme_id
        same_lang = [c for c in self.chunks if c.scheme_id == top_scheme and c.lang == lang]
        context = same_lang or [retrieved[0]]

        text = self.generator.generate(question, context, lang)
        return Answer(question, lang, text, context, scores, retrieved)
