"""Streamlit UI:  streamlit run app.py"""
import html
import re

import pandas as pd
import streamlit as st

import config
from rag_pipeline import RAGPipeline
from retriever import tokenize

st.set_page_config(page_title="Panama Papers Research Assistant", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading index (first run builds embeddings)...")
def get_pipeline():
    return RAGPipeline.from_disk_or_build()


def highlight(text, query):
    terms = set(tokenize(query))
    def repl(m):
        w = m.group(0)
        return f"<mark>{w}</mark>" if w.lower() in terms else w
    return re.sub(r"\w+", repl, html.escape(text))


def sentence_highlight(text, query):
    """Bold-highlight the sentence(s) with the greatest query-term overlap (likely supporting text)."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    terms = set(tokenize(query))
    scores = [len(terms & set(tokenize(s))) for s in sents]
    best = max(scores) if scores else 0
    out = []
    for s, sc in zip(sents, scores):
        h = highlight(s, query)
        out.append(f"<span style='background:#fff3bf'>{h}</span>" if best and sc == best else h)
    return " ".join(out)


pipe = get_pipeline()

st.title("🔎 Evidence-Based Research Assistant")
st.caption("Panama Papers corpus · Retrieval-Augmented Generation · every answer is tied to retrieved passages")

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Retrieval", ["hybrid", "vector", "bm25"],
                        index=["hybrid", "vector", "bm25"].index(config.RETRIEVAL_MODE))
    k = st.slider("Top-k passages", 1, 10, config.TOP_K)
    rerank = st.checkbox("Cross-encoder rerank", value=config.USE_RERANK)
    min_score = st.slider("Abstention threshold (min cosine)", 0.0, 0.8, float(config.MIN_SCORE), 0.01)
    providers = ["gemini", "groq", "openai", "extractive"]
    provider = st.selectbox("LLM", providers,
                            index=providers.index(config.LLM_PROVIDER) if config.LLM_PROVIDER in providers else 0)
    st.caption("'extractive' needs no API key: it quotes the best-matching sentences.")
    st.divider()
    try:
        bench = pd.read_csv(config.DATA_DIR / "benchmark_questions.csv")
        examples = bench.question.tolist()
    except Exception:
        examples = []
    example = st.selectbox("Try a benchmark question", [""] + examples)

query = st.text_input("Ask a question about the documents", value=example,
                      placeholder="e.g. How many banks registered shell companies?")

if st.button("Ask", type="primary") and query.strip():
    try:
        with st.spinner("Retrieving evidence and generating answer..."):
            res = pipe.ask(query, k=k, mode=mode, rerank=rerank, provider=provider, min_score=min_score)
    except Exception as e:     # e.g. missing API key
        st.error(f"Generation failed: {e}")
        st.stop()

    badge = {"strong": "🟢 Strong", "moderate": "🟡 Moderate", "insufficient": "🔴 Insufficient"}[res.strength]
    c1, c2, c3 = st.columns(3)
    c1.metric("Evidence strength", badge.split(" ", 1)[1], help="Based on best cosine similarity")
    c2.metric("Top similarity", f"{res.top_score:.2f}")
    c3.metric("Latency", f"{res.seconds:.1f}s")

    st.subheader("Answer")
    if res.status == "abstained":
        st.warning(res.answer)
    elif res.status == "clarify":
        st.info(res.answer)
    elif res.status == "error":
        st.error(res.answer)
    else:
        st.success(res.answer)
        
    if res.cited:
        st.markdown("**Cited sources**")
        for i in res.cited:
            c = res.hits[i - 1].chunk
            urls = " · ".join(f"[link]({u})" for u in c["source_urls"][:2])
            st.markdown(f"- **[S{i}]** `{c['doc_id']}` {c['title']} ({c['reference_date']}) — {urls}")

    st.subheader("Retrieved evidence")
    for h in res.hits:
        c = h.chunk
        used = "✅ cited" if h.rank in res.cited else "retrieved"
        with st.expander(f"[S{h.rank}] {c['title']} · {c['chunk_id']} · cos {h.vector_score:.2f} · {used}",
                         expanded=h.rank in res.cited):
            st.markdown(sentence_highlight(c["text"], query), unsafe_allow_html=True)
            st.caption(f"{c['doc_id']} · {c['doc_type']} · reference date {c['reference_date']} · "
                       f"BM25 {h.bm25_score:.1f}" + (f" · rerank {h.rerank_score:.2f}" if h.rerank_score is not None else ""))
            if c["source_urls"]:
                st.caption("Sources: " + " | ".join(c["source_urls"]))
            if st.toggle("Show full source document", key=f"doc{h.rank}"):
                path = config.DATA_DIR / "documents" / c["file_name"]
                st.text(path.read_text(encoding="utf-8"))
