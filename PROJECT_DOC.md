# Project Document: Local-Language RAG Assistant for Government Schemes

Languages: **Telugu, Hindi, Tamil, English** | Language: **Python** | Cost: **free, runs offline on a laptop**

---

## 1. What is this project? (in plain words)

A chatbot that answers questions about government schemes **using real documents**, in the user's own language.

> A farmer asks: "ట్రాక్టర్ కొనడానికి సబ్సిడీ ఎంత వస్తుంది?" (How much subsidy do I get to buy a tractor?)
> The bot finds the tractor-subsidy document and replies in Telugu: "...ఖర్చులో 40 నుంచి 50 శాతం వరకు సబ్సిడీ ఇస్తారు..." (40 to 50 percent of the cost), and shows which document it used.

**Why "RAG"?** RAG = *Retrieval-Augmented Generation*.
A normal chatbot answers from memory and sometimes makes things up. A RAG bot first **looks up** the relevant document, then **answers from that text**. So the answer is traceable and more trustworthy. That matters a lot for money, health, and legal information.

## 2. How it works (4 steps)

```
 Question ──► [1 Ingest]  ──► [2 Retrieve] ──► [3 Generate] ──► Answer + source
 (voice or    split docs      find best        write answer
  text)       into chunks     chunks           from chunks
```

| Step | What happens | File |
|---|---|---|
| 0. Voice (optional) | A recorded question is converted to text (Whisper) | `ragbot/voice.py` |
| 1. Ingest | Read the scheme files, cut them into sentence-based chunks | `ragbot/ingest.py` |
| 2. Retrieve | Score every chunk against the question, take the top-k | `ragbot/retriever.py` |
| 3. Generate | Write the answer using only the retrieved chunks | `ragbot/generator.py` |
| 4. Evaluate | Measure how good retrieval and answers are | `ragbot/metrics.py`, `ragbot/evaluate.py` |

`ragbot/pipeline.py` connects all the steps. `ragbot/__main__.py` is the command line. `app.py` is the web page.

### 2.1 Retrieval options

- **tfidf (default)**: Compares the question with each chunk using character n-grams (small pieces of 2 to 4 letters). It needs no language-specific tools, so it works for Telugu, Hindi and Tamil out of the box.
  Weakness: it matches *words*, not *meaning*.
- **embed**: A multilingual neural model turns text into vectors, so "free lawyer" can match "legal aid". Needs `pip install sentence-transformers`.
- **hybrid**: Combines both rankings (Reciprocal Rank Fusion). Usually the best choice.

### 2.2 Answer options

- **extractive (default)**: Copies the best sentences from the document. It cannot invent facts, so it is the safest baseline.
- **hf / ollama (optional)**: A small local LLM writes a smoother answer from the same chunks. More natural, but it *can* hallucinate, so you should check it with the faithfulness metric.

### 2.3 Answering in the user's language

The language is detected from the script (Telugu, Devanagari, Tamil letters). After the best scheme is found, the bot answers from that scheme's document **in the user's language** when it exists.

## 3. How we measure quality

Evaluation set: `data/eval_set.jsonl` has **24 questions** (6 schemes × 4 languages), each with the correct scheme.

| Metric | Meaning in simple words |
|---|---|
| **recall@k** | Out of all questions, how often was the correct scheme within the top-k results? recall@1 = the very first result was right. |
| **MRR** | Rewards the correct result being near the top. 1.0 = always first. 0.5 = usually second. |
| **Faithfulness** | Is every sentence of the answer backed by the source? Each sentence is labelled *supported / partial / unsupported*. A number that does not appear in the source (e.g. "₹5 lakh" when the source says "₹3 lakh") is flagged immediately. |
| **Key-fact accuracy** | Does the answer contain the expected fact (for example "6,000")? |

### Results (default setup: tfidf + extractive)

| Group | recall@1 | recall@3 | MRR | Faithfulness | Key fact |
|---|---|---|---|---|---|
| All (24) | 0.96 | 0.96 | 0.96 | 1.00 | 0.96 |
| English | 0.83 | 0.83 | 0.83 | 1.00 | 0.83 |
| Hindi | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Tamil | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Telugu | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**Honest reading of these numbers**
- The one miss: *"How can a woman get a free lawyer?"* The document says "legal aid", not "lawyer". Keyword matching cannot bridge this. The `hybrid` retriever (embeddings) is designed to fix exactly this type of failure. Re-run `python -m ragbot eval --retriever hybrid` after installing sentence-transformers to compare. **I could not run the embedding model in my build environment, so that comparison is not yet measured.**
- Faithfulness is 1.00 because the extractive generator only copies text. The metric becomes meaningful when you switch to `--generator hf`.
- The eval set is small and each document is short, so it is easy. For a real project, use real scheme PDFs and 100+ questions.

## 4. Folder guide

```
local_language_rag/
├── PROJECT_DOC.md        <- this file
├── README.md             <- quick start
├── requirements.txt
├── app.py                <- web UI (streamlit)
├── ragbot/
│   ├── config.py         <- paths, language detection
│   ├── ingest.py         <- load + chunk documents
│   ├── retriever.py      <- tfidf / embedding / hybrid search
│   ├── generator.py      <- extractive / local LLM answers
│   ├── pipeline.py       <- connects everything
│   ├── metrics.py        <- recall@k, MRR, faithfulness
│   ├── evaluate.py       <- runs the eval set, writes reports
│   ├── voice.py          <- speech to text (Whisper)
│   └── __main__.py       <- command line
├── data/
│   ├── docs/             <- scheme documents (name: <scheme>.<lang>.txt)
│   └── eval_set.jsonl    <- 24 test questions
├── tests/test_basic.py
└── results/              <- evaluation reports
```

## 5. How to run

```bash
pip install -r requirements.txt

python -m ragbot ask "ట్రాక్టర్ కొనడానికి సబ్సిడీ ఎంత వస్తుంది?"   # one question
python -m ragbot ask                                              # interactive chat
python -m ragbot eval                                             # measure quality
python tests/test_basic.py                                        # unit tests

# Optional upgrades
pip install sentence-transformers
python -m ragbot eval --retriever hybrid

pip install faster-whisper
python -m ragbot voice my_question.wav --lang te

pip install streamlit
streamlit run app.py
```

## 6. Use your own documents

1. Put files in `data/docs/` named `<scheme>.<lang>.txt` (also `.md` or `.pdf` with `pip install pypdf`). Example: `rythu_bima.te.txt`.
2. Add questions to `data/eval_set.jsonl` (one JSON per line: question, lang, gold_scheme, must_contain).
3. Run `python -m ragbot eval`.

**Important:** the sample documents here are short **illustrative summaries** written for this project. Before showing this to real users, replace them with the official documents and check the numbers (amounts, percentages, deadlines change).

## 7. Ideas to extend (for extra marks)

1. Compare `tfidf` vs `embed` vs `hybrid` in a results table (needs sentence-transformers).
2. Plug in a local LLM (`--generator hf`) and compare faithfulness against extractive.
3. Add a reranker or query translation to fix the "free lawyer" type of miss.
4. Add more schemes, real PDFs, and a bigger evaluation set.
5. Add text-to-speech so the answer is spoken back.
6. Reuse `metrics.faithfulness` as the base of the hallucination-detector project.

## 8. Likely viva questions

- **What is RAG and why use it?** It retrieves real documents first, then answers from them, reducing hallucination and giving sources.
- **Why character n-grams?** They work across scripts and spelling variations without a language-specific tokenizer.
- **Why does Python's `\w` break Telugu words?** It ignores vowel signs (combining marks), so words get cut. We use explicit Unicode ranges in `config.TOKEN_PATTERN`.
- **What is recall@k vs MRR?** recall@k asks "was it in the top k?"; MRR also considers *how high* it was.
- **How do you detect hallucination?** Check each answer sentence against the source text, and flag numbers that the source does not contain.
- **What are the limitations?** Small eval set, keyword retrieval misses synonyms, no multi-turn memory, sample documents are illustrative.
