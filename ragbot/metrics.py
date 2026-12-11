"""Evaluation metrics: retrieval quality and answer faithfulness.

Retrieval
---------
recall@k : did the correct scheme appear in the top-k retrieved chunks?
MRR      : 1 / rank of the first correct chunk (higher = correct chunk is nearer the top).

Faithfulness (is the answer supported by the source?)
-----------------------------------------------------
Each answer sentence is checked against the context:
  * its character 4-grams must mostly appear in the context  (wording support), and
  * every number in it must appear in the context            (catches "5 lakh" vs "3 lakh").
Label: supported / partial / unsupported. Faithfulness = share of supported sentences.
"""

from __future__ import annotations

import re

from .ingest import split_sentences

_NUM = re.compile(r"\d[\d,\.]*")


def _ngrams(text: str, n: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower())
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}


def _numbers(text: str) -> set[str]:
    return {m.rstrip(".,") for m in _NUM.findall(text)}


def sentence_support(sentence: str, context: str) -> dict:
    grams = _ngrams(sentence)
    overlap = len(grams & _ngrams(context)) / max(len(grams), 1)
    nums = _numbers(sentence)
    missing = sorted(n for n in nums if n not in _numbers(context))
    if missing:
        label = "unsupported"          # a number that is not in the source = hallucination
    elif overlap >= 0.7:
        label = "supported"
    elif overlap >= 0.4:
        label = "partial"
    else:
        label = "unsupported"
    return {"sentence": sentence, "overlap": round(overlap, 3), "missing_numbers": missing, "label": label}


def faithfulness(answer: str, context: str) -> dict:
    rows = [sentence_support(s, context) for s in split_sentences(answer)]
    if not rows:
        return {"score": 0.0, "sentences": []}
    supported = sum(r["label"] == "supported" for r in rows)
    return {"score": supported / len(rows), "sentences": rows}


def recall_at_k(retrieved_scheme_ids: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in retrieved_scheme_ids[:k] else 0.0


def reciprocal_rank(retrieved_scheme_ids: list[str], gold: str) -> float:
    for rank, sid in enumerate(retrieved_scheme_ids, start=1):
        if sid == gold:
            return 1.0 / rank
    return 0.0
