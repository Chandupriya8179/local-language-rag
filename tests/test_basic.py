"""Run with:  python -m pytest tests -q     (or just: python tests/test_basic.py)"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ragbot.config import detect_language
from ragbot.ingest import chunk_text, split_sentences
from ragbot.metrics import faithfulness, recall_at_k, reciprocal_rank
from ragbot.pipeline import RagPipeline


def test_language_detection():
    assert detect_language("ట్రాక్టర్ సబ్సిడీ") == "te"
    assert detect_language("ट्रैक्टर सब्सिडी") == "hi"
    assert detect_language("டிராக்டர் மானியம்") == "ta"
    assert detect_language("tractor subsidy") == "en"


def test_sentence_split_handles_danda():
    assert len(split_sentences("यह पहला है। यह दूसरा है।")) == 2


def test_chunking_keeps_sentences_whole():
    text = " ".join(f"Sentence number {i} is here." for i in range(30))
    chunks = chunk_text(text, max_chars=200)
    assert len(chunks) > 1 and all(len(c) <= 260 for c in chunks)


def test_retrieval_metrics():
    assert recall_at_k(["a", "b", "c"], "b", 1) == 0.0
    assert recall_at_k(["a", "b", "c"], "b", 2) == 1.0
    assert reciprocal_rank(["a", "b", "c"], "c") == 1 / 3


def test_faithfulness_catches_wrong_number():
    source = "The scheme gives a loan of up to ₹3 lakh at a subsidised interest rate."
    good = faithfulness("The scheme gives a loan of up to ₹3 lakh.", source)
    bad = faithfulness("The scheme gives a loan of up to ₹5 lakh.", source)
    assert good["score"] == 1.0
    assert bad["score"] == 0.0 and bad["sentences"][0]["missing_numbers"] == ["5"]


def test_end_to_end_telugu():
    pipe = RagPipeline()
    ans = pipe.ask("పీఎం-కిసాన్ పథకంలో రైతులకు ఏటా ఎంత డబ్బు వస్తుంది?")
    assert ans.lang == "te" and "6,000" in ans.text
    assert ans.sources[0].scheme_id == "pm_kisan"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
