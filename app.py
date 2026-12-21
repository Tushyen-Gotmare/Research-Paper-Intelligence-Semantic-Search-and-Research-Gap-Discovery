"""Streamlit application for Research Paper Intelligence.

A clean, portfolio-ready interface for searching research papers using
either TF-IDF keyword retrieval or semantic sentence-embedding retrieval.

Run with:
    streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from config import APP_TITLE, APP_PAGE_ICON, TOP_K, DATA_DIR
from database import (
    init_db,
    get_paper_count,
    log_search_query,
    get_connection,
    TABLE_SEARCH_QUERIES,
)
from tfidf_retrieval import TfidfRetrieval
from semantic_retrieval import SemanticRetrieval
from viz import FIG_DIR


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_PAGE_ICON,
    layout="wide",
)

st.title(f"{APP_PAGE_ICON} {APP_TITLE}")
st.markdown(
    "Search research papers on **Retrieval-Augmented Generation (RAG)** using "
    "traditional keyword matching (TF-IDF) or semantic sentence embeddings."
)

# ---------------------------------------------------------------------------
# Initialize database and cache models
# ---------------------------------------------------------------------------
@st.cache_resource
def init_database():
    init_db()
    return get_paper_count()


@st.cache_resource
def load_tfidf():
    return TfidfRetrieval.load()


@st.cache_resource
def load_semantic():
    return SemanticRetrieval.load()


paper_count = init_database()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Settings")
method = st.sidebar.radio(
    "Retrieval method",
    ["TF-IDF (keyword)", "Semantic (embeddings)", "Both (compare)"],
    index=2,
    help="TF-IDF matches keywords. Semantic matches meaning using sentence embeddings.",
)

top_k = st.sidebar.slider("Number of results", min_value=1, max_value=10, value=TOP_K)

st.sidebar.divider()
st.sidebar.metric("Papers in database", paper_count)
st.sidebar.caption("Source: arXiv API (RAG topic)")

# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------
try:
    tfidf_model = load_tfidf()
    semantic_model = load_semantic()
    models_loaded = True
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to load retrieval models: {exc}")
    models_loaded = False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _render_results(results: list[dict]):
    """Render a list of search result dicts as cards."""
    if not results:
        st.write("No results.")
        return
    for r in results:
        with st.container():
            st.markdown(
                f"**#{r['rank']}  [{r['paper_id']}]  {r['title']}**"
            )
            st.caption(
                f"Score: {r['score']:.3f}  |  "
                f"Published: {r['published_date'][:10] if r['published_date'] else 'N/A'}  |  "
                f"Categories: {r['categories']}"
            )
            with st.expander("Abstract"):
                st.write(r["abstract"] if r["abstract"] else "No abstract available.")
            st.write(f"**Authors:** {r['authors']}")
            st.markdown(f"[Open on arXiv]({r['paper_url']})")
            st.divider()


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------
query = st.text_input(
    "Enter your research query",
    placeholder="e.g. How does RAG reduce hallucination in large language models?",
)

col_search, col_clear = st.columns([1, 1])
with col_search:
    search_clicked = st.button("Search", type="primary", use_container_width=True)
with col_clear:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state.pop("last_query", None)
    st.session_state.pop("last_results", None)

# ---------------------------------------------------------------------------
# Run search
# ---------------------------------------------------------------------------
if search_clicked and query and models_loaded:
    with st.spinner("Searching..."):
        results = {}
        if method in ("TF-IDF (keyword)", "Both (compare)"):
            results["TF-IDF"] = tfidf_model.search(query, top_k=top_k)
        if method in ("Semantic (embeddings)", "Both (compare)"):
            results["Semantic"] = semantic_model.search(query, top_k=top_k)

    # Log to database
    for m in results:
        log_search_query(query, "tfidf" if m == "TF-IDF" else "semantic")

    st.session_state["last_query"] = query
    st.session_state["last_results"] = results
    st.session_state["last_method"] = method

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
if "last_results" in st.session_state and st.session_state["last_results"]:
    query_text = st.session_state["last_query"]
    results = st.session_state["last_results"]
    disp_method = st.session_state.get("last_method", method)

    st.divider()
    st.subheader(f"Results for: *{query_text}*")

    if disp_method == "Both (compare)":
        # Side-by-side comparison
        tfidf_res = results.get("TF-IDF", [])
        sem_res = results.get("Semantic", [])

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🔤 TF-IDF (Keyword)")
            _render_results(tfidf_res)
        with col2:
            st.markdown("### 🧠 Semantic (Embeddings)")
            _render_results(sem_res)

        # Simple comparison summary
        st.divider()
        st.subheader("Quick Comparison")
        tfidf_ids = {r["paper_id"] for r in tfidf_res}
        sem_ids = {r["paper_id"] for r in sem_res}
        overlap = tfidf_ids & sem_ids
        st.write(
            f"• TF-IDF top {top_k}: {len(tfidf_ids)} papers  |  "
            f"Semantic top {top_k}: {len(sem_ids)} papers  |  "
            f"Overlap: {len(overlap)} papers"
        )
    else:
        label = "TF-IDF" if disp_method == "TF-IDF (keyword)" else "Semantic"
        st.markdown(f"### {label} Results")
        _render_results(results[label])

    # Search history
    st.divider()
    st.subheader("Search History (this session)")
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if query_text not in st.session_state["history"]:
        st.session_state["history"].insert(0, query_text)
        st.session_state["history"] = st.session_state["history"][:10]

    for i, past_q in enumerate(st.session_state["history"]):
        st.write(f"{i + 1}. {past_q}")
else:
    st.info("Enter a query and click Search to see results.")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Research Paper Intelligence — Semantic Search and Research Gap Discovery. "
    "Built with scikit-learn, sentence-transformers, SQLite, and Streamlit. "
    "All models run locally on CPU."
)
