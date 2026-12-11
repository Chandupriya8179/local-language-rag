# Local-Language RAG Assistant (Telugu / Hindi / Tamil / English)

A chatbot that answers questions about government schemes from real documents, in the user's language. Free, offline, pure Python.

Start with **PROJECT_DOC.md**. It explains everything in simple terms.

## Quick start

```bash
pip install -r requirements.txt
python -m ragbot ask "ట్రాక్టర్ కొనడానికి సబ్సిడీ ఎంత వస్తుంది?"
python -m ragbot eval
python tests/test_basic.py
```

Optional: `sentence-transformers` (better retrieval), `faster-whisper` (voice), `streamlit` (web UI, `streamlit run app.py`), `transformers` (LLM answers).

The sample documents are illustrative summaries. Replace them with official documents before real use.
