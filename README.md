# Research Paper Intelligence: Semantic Search and Research Gap Discovery

An AI-powered research paper discovery system that retrieves relevant academic papers using natural language queries. The system compares traditional keyword retrieval (TF-IDF) against semantic retrieval (sentence embeddings) through actual experiments, answering the research question: **Does semantic retrieval using sentence embeddings improve research-paper discovery compared with traditional TF-IDF keyword retrieval?**

Built with free, open-source tools only — runs entirely on CPU, no paid APIs, no cloud infrastructure.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Motivation](#motivation)
- [Research Question](#research-question)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Dataset Source](#dataset-source)
- [Installation Instructions](#installation-instructions)
- [Usage Instructions](#usage-instructions)
- [Retrieval Methodology](#retrieval-methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Experimental Results](#experimental-results)
- [Result Visualizations](#result-visualizations)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Project Structure](#project-structure)

---

## Project Overview

**Research Paper Intelligence** is a modular, research-oriented AI/ML system for discovering research papers on **Retrieval-Augmented Generation (RAG)**. Users enter a natural-language query and receive the top-5 most relevant papers from a local database of ~1,500 arXiv papers, ranked using either:

1. **TF-IDF keyword retrieval** — traditional sparse vector matching (baseline).
2. **Semantic retrieval** — dense sentence embeddings using `all-MiniLM-L6-v2`.

The system includes a complete experimental evaluation pipeline with human-labeled relevance judgments, enabling a real comparison of retrieval quality, latency, and trade-offs between the two methods.

A Streamlit web interface provides an easy-to-use demonstration suitable for portfolio showcases and interviews.

## Demo

See the app in action:

| Search Interface | Search Results Comparison |
|:---:|:---:|
| ![Streamlit search interface](images/screenshots/1.screenshot-2026-12-22-104044.png) | ![TF-IDF vs Semantic results](images/screenshots/2.screenshot-2026-12-22-103847.png) |

*Left: Natural-language search input with method selection. Right: Top-5 results from both TF-IDF and semantic retrieval side-by-side with scores, abstracts, and paper links.*

---

## Problem Statement

Researchers and practitioners face two challenges when discovering relevant literature:

1. **Keyword mismatch:** Traditional keyword search fails when relevant papers use different terminology than the query (e.g., querying "RAG hallucination" may miss papers discussing "retrieval-induced factuality errors" without keyword overlap).
2. **No baseline comparison:** Most semantic search demos show results without comparing against a traditional baseline or measuring whether the semantic approach actually improves retrieval quality.

This project addresses both by building a working retrieval system and running an actual experiment comparing TF-IDF vs. semantic retrieval on labeled queries.

---

## Motivation

- Semantic search is widely claimed to outperform keyword search, but few portfolio projects demonstrate this with **real experimental metrics**.
- Most tutorials use toy datasets or pre-labeled benchmarks. This project collects real arXiv data, builds a real database, and uses human-labeled relevance judgments.
- Designed for an **8 GB RAM laptop** with no GPU — proving that serious retrieval experimentation is possible without expensive infrastructure.

---

## Research Question

**Primary:**
> Does semantic retrieval using sentence embeddings improve research-paper discovery compared with traditional TF-IDF keyword retrieval?

**Secondary:**
- Which queries benefit most from semantic retrieval?
- Does semantic retrieval perform better on queries using unfamiliar terminology?
- How does abstract length influence retrieval quality?
- What are the limitations of each retrieval method?
- What is the trade-off between retrieval quality, latency, and memory usage?

All questions are answered through **actual experiments** — no invented metrics or findings.

---

## Features

| Feature | Description |
|---------|-------------|
| **Data collection** | arXiv API client with pagination, rate-limit handling, and deduplication by arXiv ID |
| **SQLite database** | Stores papers, search queries, evaluation queries, relevance judgments, and experiment results |
| **TF-IDF retrieval** | scikit-learn `TfidfVectorizer` (unigrams + bigrams) + cosine similarity baseline |
| **Semantic retrieval** | `all-MiniLM-L6-v2` sentence embeddings + NumPy cosine similarity |
| **Evaluation** | Precision@5, Recall@5, MRR, and latency computed from human-labeled queries |
| **Visualization** | Method comparison, latency, per-query performance, and success/failure case charts |
| **Streamlit app** | Natural-language search, method selection, top-5 results, paper details, search history |

---

## System Architecture

The project follows a modular, single-machine architecture. Each component has a single responsibility and communicates through well-defined interfaces.

![System Architecture](images/architecture.svg)

### Components

| Module | Responsibility |
|--------|----------------|
| `src/config.py` | Centralized configuration (paths, model names, API limits) |
| `src/data_collection.py` | arXiv API client with pagination, rate limiting, deduplication |
| `src/cleaning.py` | Text normalization, missing-value handling, `search_text` construction |
| `src/database.py` | SQLite schema, CRUD operations for papers/queries/judgments/results |
| `src/tfidf_retrieval.py` | TF-IDF vectorization, cosine similarity search, model persistence |
| `src/semantic_retrieval.py` | Sentence Transformer embeddings, NumPy similarity, embedding persistence |
| `src/evaluation.py` | Precision@5, Recall@5, MRR, latency computation and result storage |
| `src/viz.py` | Matplotlib/Seaborn charts for experiment visualization |
| `app.py` | Streamlit application |

**Design principles:**
- No microservices, no distributed computing, no vector database (SQLite + NumPy is sufficient for ~1,500 papers).
- Models persisted to disk so the app doesn't re-train/re-encode on every launch.
- Notebooks directory kept separate for EDA and experimentation.

---

## Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Language | Python 3.12 | Core implementation |
| Data handling | pandas, NumPy | Data manipulation, similarity computation |
| Traditional retrieval | scikit-learn | TF-IDF vectorization + cosine similarity |
| Semantic retrieval | sentence-transformers (`all-MiniLM-L6-v2`) | 384-dim sentence embeddings |
| Database | SQLite | Local file-based storage |
| Application | Streamlit | Web UI |
| Visualization | matplotlib, seaborn | Experiment charts |
| API client | requests | arXiv API access |
| Config | PyYAML / Python | Settings management |

**Hardware requirements:**
- CPU-only (no GPU required)
- ~8 GB RAM sufficient
- ~2 GB disk space (models + embeddings + database)

---

## Dataset Source

- **Source:** [arXiv](https://arxiv.org/) public API (`http://export.arxiv.org/api/query`)
- **Topic:** Retrieval-Augmented Generation (RAG)
- **Target size:** ~1,500 papers
- **Fields collected:** Paper ID, Title, Abstract, Authors, Published Date, Updated Date, Categories, Paper URL
- **Rate limiting:** ~3.5 seconds between API requests (respects arXiv's 1 request/second guideline)
- **Pagination:** `start` / `max_results` parameters, 100 results per page
- **Deduplication:** By arXiv ID (version suffix stripped, e.g. `2612.30830v1` → `2612.30830`)

**Category distribution (top 5):**
| Category | Count |
|----------|-------|
| cs.AI | 719 |
| cs.CL | 593 |
| cs.IR | 446 |
| cs.LG | 221 |
| cs.CR | 149 |

---

## Installation Instructions

### Prerequisites

- Python 3.10 or higher
- pip
- 8 GB RAM (recommended)
- Internet connection (for initial arXiv data collection and model download)

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

**Note:** `sentence-transformers` will download the `all-MiniLM-L6-v2` model (~80 MB) on first run from Hugging Face (free, no API key required).

### Step 3: Collect data (one-time)

```bash
python scripts/load_papers.py
```

This queries arXiv, collects ~1,500 RAG papers, and stores them in `data/papers.sqlite`. Expect 5–10 minutes due to arXiv rate limiting.

### Step 4: Verify data quality

```bash
python scripts/verify_data.py
```

---

## Usage Instructions

### Option A: Streamlit Application (Recommended)

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**Features available:**
1. Enter a natural-language research query (e.g., "How does RAG reduce hallucination?")
2. Select retrieval method: TF-IDF, Semantic, or Both (compare)
3. Adjust number of results (1–10)
4. View top papers with title, abstract, authors, date, categories, URL, and score
5. Expand abstracts to read full text
6. Click links to open papers on arXiv
7. View search history (current session)

### Option B: Python API

```python
from src.tfidf_retrieval import TfidfRetrieval
from src.semantic_retrieval import SemanticRetrieval

# Load models
tfidf = TfidfRetrieval.load()
semantic = SemanticRetrieval.load()

# Search
results = tfidf.search("how does RAG reduce hallucination", top_k=5)
results = semantic.search("how does RAG reduce hallucination", top_k=5)
```

### Option C: Run Evaluation

Requires human relevance judgments stored in the database (see `data/evaluation_labeling_reference.txt` for the labeling format).

```python
from src.evaluation import run_evaluation, aggregate_metrics
from src.tfidf_retrieval import TfidfRetrieval
from src.semantic_retrieval import SemanticRetrieval

tfidf = TfidfRetrieval.load()
semantic = SemanticRetrieval.load()
df = run_evaluation(tfidf, semantic, top_k=5)
print(aggregate_metrics(df))
```

### Option D: Generate Visualizations

```python
from src.viz import generate_all_visualizations
paths = generate_all_visualizations()
```

Charts saved to `data/figures/`.

---

## Retrieval Methodology

### TF-IDF (Baseline)

1. **Corpus:** Each paper's `search_text` = title (weighted ×2) + abstract.
2. **Vectorization:** `TfidfVectorizer` with:
   - `stop_words='english'`
   - `ngram_range=(1, 2)` (unigrams + bigrams)
   - `max_df=0.85`, `min_df=2`
   - `sublinear_tf=True`
3. **Similarity:** Cosine similarity between query TF-IDF vector and all document vectors.
4. **Output:** Top-K papers ranked by similarity score.

**Document matrix shape:** (1,500, 25,207) — sparse TF-IDF features.

### Semantic Retrieval

1. **Model:** `all-MiniLM-L6-v2` (384-dimensional embeddings, ~80 MB, CPU-friendly).
2. **Corpus:** Same `search_text` as TF-IDF.
3. **Encoding:** All 1,500 papers encoded once, L2-normalized, saved to `data/embeddings.npy`.
4. **Query encoding:** User query encoded to a 384-dim vector, L2-normalized.
5. **Similarity:** Dot product of L2-normalized vectors = cosine similarity (computed via NumPy matrix multiplication).
6. **Output:** Top-K papers ranked by similarity score.

**Embedding matrix shape:** (1,500, 384).

### Key Difference

| Aspect | TF-IDF | Semantic |
|--------|--------|----------|
| Representation | Sparse word-frequency vectors | Dense meaning vectors |
| Matching | Exact word/phrase overlap | Semantic similarity |
| Terminology | Requires shared vocabulary | Can match related concepts |
| Latency | ~14ms per query | ~24ms per query (after model load) |

---

## Evaluation Metrics

All metrics are computed from **actual experiments** on human-labeled queries. No results are invented.

### Metrics Defined

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Precision@5** | (relevant in top-5) / 5 | Of the 5 returned, how many are useful? |
| **Recall@5** | (relevant in top-5) / (total relevant) | Of all useful papers, how many did we find? |
| **MRR** | 1 / rank of first relevant result | How high is the first useful paper ranked? |
| **Latency** | Wall-clock time per query | Search speed in milliseconds |

### Evaluation Dataset

- **Queries:** 40 natural-language RAG research queries stored in SQLite
- **Ground truth:** Human relevance judgments (stored in `relevance_judgments` table)
- **Format:** `query_id N: relevant paper_ids = id1, id2, ...` or `query_id N: none`

### Experimental Results

Results below are from **5 labeled queries** (initial subset). More labeling is needed for conclusive findings.

#### Per-Query Results

| Query | Method | Precision@5 | Recall@5 | MRR | Latency (ms) |
|-------|--------|-------------|----------|-----|--------------|
| What is RAG? | TF-IDF | 0.20 | 0.50 | 0.20 | 26 |
| What is RAG? | Semantic | 0.20 | 0.50 | 1.00 | 5,996* |
| RAG hallucination | TF-IDF | 0.40 | 1.00 | 1.00 | 13 |
| RAG hallucination | Semantic | 0.40 | 1.00 | 0.25 | 28 |
| Dense passage retrieval | TF-IDF | 0.20 | 0.50 | 0.33 | 11 |
| Dense passage retrieval | Semantic | 0.20 | 0.50 | 1.00 | 26 |
| RAG for QA | TF-IDF | 0.40 | 1.00 | 1.00 | 11 |
| RAG for QA | Semantic | 0.20 | 0.50 | 1.00 | 23 |
| RAG evaluation | TF-IDF | 0.20 | 0.50 | 1.00 | 10 |
| RAG evaluation | Semantic | 0.20 | 0.50 | 0.50 | 24 |

*\*Includes one-time model loading (~6 seconds). Subsequent semantic queries: ~23–28ms.*

#### Aggregated Results (Mean ± Std)

| Method | n_queries | Precision@5 | Recall@5 | MRR | Latency (ms) |
|--------|-----------|-------------|----------|-----|--------------|
| TF-IDF | 5 | 0.28 ± 0.11 | 0.70 ± 0.27 | 0.71 ± 0.40 | 14.2 ± 6.8 |
| Semantic | 5 | 0.24 ± 0.09 | 0.60 ± 0.22 | 0.75 ± 0.35 | 1,219.4 ± 2,670.4* |

*\*Latency skewed by one-time model load on first query.*

#### Interpretation (Preliminary)

- **TF-IDF** shows slightly higher Precision@5 and Recall@5 on this small sample — it retrieves more of the labeled relevant papers within the top 5.
- **Semantic** shows slightly higher MRR — when it finds relevant papers, they tend to appear at rank #1 more often.
- **TF-IDF is substantially faster** (~14ms vs ~24ms per query after model warm-up).
- **The differences are small** and not statistically conclusive with only 5 queries. More labeled queries are needed to determine whether semantic retrieval is meaningfully better.

**Research question status:** Inconclusive with current data. The project is designed so you can continue labeling queries and re-running the evaluation to reach a definitive answer.

---

## Result Visualizations

Four charts are generated in `data/figures/`:

| Chart | File | Description |
|-------|------|-------------|
| Method comparison | `method_comparison.png` | Mean Precision@5, Recall@5, MRR for TF-IDF vs Semantic |
| Latency comparison | `latency_comparison.png` | Mean retrieval latency by method |
| Query-level performance | `query_level_performance.png` | Per-query Precision@5, grouped by method |
| Success/failure cases | `success_failure_cases.png` | Queries where one method clearly outperforms the other |

Generate them with:

```bash
python -c "from src.viz import generate_all_visualizations; generate_all_visualizations()"
```

---

## Limitations

1. **Small evaluation set:** Results based on 5 labeled queries — not statistically conclusive.
2. **Single topic:** Dataset limited to RAG papers from arXiv; findings may not generalize to other domains.
3. **No hybrid retrieval:** TF-IDF and semantic are tested separately; no combination or reranking yet.
4. **No cross-encoder reranking:** Results are from single-stage retrieval only.
5. **Abstract-only semantic matching:** Embeddings use title + abstract, not full paper text.
6. **Human labeling subjectivity:** Relevance judgments reflect one person's interpretation; inter-annotator agreement not measured.
7. **arXiv only:** Does not include papers from other venues (conference proceedings, journals not on arXiv).

---

## Future Improvements

| Priority | Feature | Description |
|----------|---------|-------------|
| High | More evaluation labels | Label remaining 35 queries for statistically significant results |
| High | Complete README results | Update experimental results section with full 40-query evaluation |
| Medium | Hybrid retrieval | Combine TF-IDF + semantic scores (weighted fusion or RRF) |
| Medium | Cross-encoder reranking | Lightweight cross-encoder to re-rank top candidates |
| Medium | Query expansion | Automatically expand queries with related terms |
| Low | Topic clustering | Cluster papers to discover research themes |
| Low | Research gap analysis | Identify under-explored subtopics (exploratory, not scientifically verified) |
| Low | Full-text search | Index full paper text where available |

---

## Project Structure

```
Research Paper Intelligence Semantic Search and Research Gap Discovery/
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── src/
│   ├── __init__.py
│   ├── config.py                   # Centralized configuration
│   ├── data_collection.py          # arXiv API client
│   ├── cleaning.py                 # Text preprocessing
│   ├── database.py                 # SQLite schema & queries
│   ├── tfidf_retrieval.py          # TF-IDF baseline
│   ├── semantic_retrieval.py       # Sentence embedding retrieval
│   ├── evaluation.py               # Metrics computation
│   └── viz.py                      # Visualization charts
├── data/
│   ├── papers.sqlite               # SQLite database
│   ├── embeddings.npy              # Saved semantic embeddings
│   ├── tfidf_vectorizer.pkl        # Saved TF-IDF model
│   ├── tfidf_matrix.pkl            # Saved TF-IDF document matrix
│   ├── evaluation_labeling_reference.txt  # Query labeling reference
│   └── figures/                    # Generated charts
├── scripts/
│   ├── load_papers.py              # One-time arXiv data load
│   ├── verify_data.py              # Data quality verification
│   ├── setup_evaluation.py         # Store evaluation queries
│   └── make_labeling_reference.py  # Generate labeling reference
└── notebooks/                      # EDA and experimentation (empty)
```

---

## License

MIT License. Free to use for personal, academic, and commercial purposes.

---

## Citation

If you use this project in your work, please cite:

```
Research Paper Intelligence: Semantic Search and Research Gap Discovery
A modular retrieval system comparing TF-IDF vs semantic retrieval on arXiv RAG papers.
```

---

**Built with:** Python, scikit-learn, sentence-transformers, SQLite, Streamlit, matplotlib, seaborn — all free and open-source.

**Hardware:** Tested on an 8 GB RAM laptop, CPU-only. No GPU, no paid APIs, no cloud infrastructure required.