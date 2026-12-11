"""Step 2 of RAG: find the chunks most relevant to a question.

Three retrievers, all with the same interface  search(query, k) -> [(chunk, score)]:

* TfidfRetriever      - free, instant, works offline for every Indian script
                        (uses character n-grams, so no language-specific tokenizer).
* EmbeddingRetriever  - multilingual sentence embeddings (optional, needs
                        `pip install sentence-transformers`). Understands meaning,
                        and can match a Telugu question to a Hindi/English document.
* HybridRetriever     - combines both with Reciprocal Rank Fusion (usually best).
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

from .config import EMBED_MODEL, TOKEN_PATTERN
from .ingest import Chunk


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        # Character n-grams are robust to spelling variants and work in any script.
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, lowercase=True
        )
        # Whole words (with Indic vowel signs kept inside the word).
        self.word_vec = TfidfVectorizer(
            token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True, lowercase=True
        )
        self.matrix = hstack([self.char_vec.fit_transform(texts), self.word_vec.fit_transform(texts)]).tocsr()

    def scores(self, query: str) -> np.ndarray:
        q = hstack([self.char_vec.transform([query]), self.word_vec.transform([query])]).tocsr()
        return (self.matrix @ q.T).toarray().ravel()

    def search(self, query: str, k: int = 3):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in top]


class EmbeddingRetriever:
    name = "embed"

    def __init__(self, chunks: list[Chunk], model_name: str = EMBED_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "EmbeddingRetriever needs sentence-transformers: pip install sentence-transformers"
            ) from exc
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode(
            [c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False
        )

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return self.matrix @ q

    def search(self, query: str, k: int = 3):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in top]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.parts = [TfidfRetriever(chunks), EmbeddingRetriever(chunks)]

    def search(self, query: str, k: int = 3):
        fused = np.zeros(len(self.chunks))
        for part in self.parts:
            order = np.argsort(-part.scores(query))
            for rank, idx in enumerate(order):
                fused[idx] += 1.0 / (self.rrf_k + rank + 1)
        top = np.argsort(-fused)[:k]
        return [(self.chunks[i], float(fused[i])) for i in top]


def build_retriever(kind: str, chunks: list[Chunk]):
    kind = kind.lower()
    if kind == "tfidf":
        return TfidfRetriever(chunks)
    if kind == "embed":
        return EmbeddingRetriever(chunks)
    if kind == "hybrid":
        return HybridRetriever(chunks)
    raise ValueError("retriever must be one of: tfidf, embed, hybrid")
