"""Web UI.   Run:  streamlit run app.py     (pip install streamlit)

Type a question or upload a recorded voice question (needs faster-whisper).
"""

import tempfile

import streamlit as st

from ragbot import RagPipeline
from ragbot.metrics import faithfulness

st.set_page_config(page_title="Scheme Assistant", page_icon="🌾")
st.title("🌾 Government Scheme Assistant")
st.caption("Ask in Telugu, Hindi, Tamil or English. Answers come only from the documents.")

with st.sidebar:
    retriever = st.selectbox("Retriever", ["tfidf", "embed", "hybrid"])
    generator = st.selectbox("Answer writer", ["extractive", "hf", "ollama"])


@st.cache_resource
def load(retriever, generator):
    return RagPipeline(retriever=retriever, generator=generator)


pipe = load(retriever, generator)

question = st.text_input("Your question")
audio = st.file_uploader("...or upload a voice question", type=["wav", "mp3", "m4a", "ogg"])

if audio is not None:
    from ragbot.voice import transcribe

    with tempfile.NamedTemporaryFile(suffix="." + audio.name.split(".")[-1], delete=False) as tmp:
        tmp.write(audio.read())
    question, heard_lang = transcribe(tmp.name)
    st.info(f"Heard ({heard_lang}): {question}")

if question:
    ans = pipe.ask(question)
    st.subheader("Answer")
    st.write(ans.text)
    check = faithfulness(ans.text, " ".join(c.text for c in ans.sources))
    st.caption(f"Faithfulness check: {check['score']:.0%} of sentences supported by the source")
    with st.expander("Sources"):
        for c in ans.sources:
            st.markdown(f"**{c.source}**\n\n{c.text}")
