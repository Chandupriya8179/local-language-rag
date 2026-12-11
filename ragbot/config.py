"""Central settings and tiny language helpers."""

from __future__ import annotations

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT, "data", "docs")
EVAL_SET = os.path.join(ROOT, "data", "eval_set.jsonl")
RESULTS_DIR = os.path.join(ROOT, "results")

LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil"}

# Unicode blocks used to guess the language of a piece of text.
_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "te": (0x0C00, 0x0C7F),  # Telugu
    "ta": (0x0B80, 0x0BFF),  # Tamil
}

# Multilingual embedding model (optional, downloaded once from Hugging Face).
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Small instruction model for optional LLM answers (runs on CPU/free Colab GPU).
HF_LLM = "Qwen/Qwen2.5-1.5B-Instruct"

# Characters that count as part of a word, including Indic vowel signs.
# (Python's \w does NOT match Indic combining marks, so we add the ranges.)
TOKEN_PATTERN = r"[\wऀ-෿]+"
_TOKEN_RE = re.compile(TOKEN_PATTERN)


def detect_language(text: str) -> str:
    """Return 'te', 'hi', 'ta' or 'en' by counting characters per script."""
    counts = {code: 0 for code in _SCRIPT_RANGES}
    for ch in text:
        cp = ord(ch)
        for code, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[code] += 1
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "en"


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())
