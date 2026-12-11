"""Step 1 of RAG: load documents and cut them into small searchable chunks."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .config import DOCS_DIR

# Sentence endings for English (. ? !) and Indic languages (danda ।).
_SENT_SPLIT = re.compile(r"(?<=[.?!।])\s+")


@dataclass
class Chunk:
    chunk_id: str          # e.g. "pm_kisan.te#0"
    scheme_id: str         # e.g. "pm_kisan"  (what the question is "about")
    lang: str              # "te", "hi", "ta", "en"
    text: str
    source: str            # file name
    meta: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def chunk_text(text: str, max_chars: int = 600, overlap_sentences: int = 1) -> list[str]:
    """Group whole sentences into chunks of at most `max_chars` characters."""
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    for sent in sentences:
        if current and len(" ".join(current + [sent])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _read_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install pypdf to read PDFs: pip install pypdf") from exc
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_chunks(docs_dir: str = DOCS_DIR, max_chars: int = 600) -> list[Chunk]:
    """Read every .txt/.md/.pdf file in `docs_dir`.

    File naming convention:  <scheme_id>.<lang>.<ext>   e.g. pm_kisan.te.txt
    If the language part is missing it defaults to 'en'.
    """
    chunks: list[Chunk] = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.lower().endswith((".txt", ".md", ".pdf")):
            continue
        parts = name.rsplit(".", 2)
        if len(parts) == 3 and len(parts[1]) == 2:
            scheme_id, lang = parts[0], parts[1]
        else:
            scheme_id, lang = os.path.splitext(name)[0], "en"
        text = _read_file(os.path.join(docs_dir, name))
        for i, piece in enumerate(chunk_text(text, max_chars=max_chars)):
            chunks.append(
                Chunk(
                    chunk_id=f"{scheme_id}.{lang}#{i}",
                    scheme_id=scheme_id,
                    lang=lang,
                    text=piece,
                    source=name,
                )
            )
    if not chunks:
        raise RuntimeError(f"No documents found in {docs_dir}")
    return chunks
