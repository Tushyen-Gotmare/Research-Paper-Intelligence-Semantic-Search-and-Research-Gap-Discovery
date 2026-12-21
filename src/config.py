"""Project configuration settings.

All paths, model names, API limits, and experiment settings live here so the
rest of the codebase stays free of hard-coded values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "papers.sqlite"
RAW_DATA_DIR = DATA_DIR / "raw"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Make sure data directories exist at import time
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# arXiv API settings
# ---------------------------------------------------------------------------
ARXIV_API_URL = "http://export.arxiv.org/api/query"
ARXIV_MAX_RESULTS_PER_PAGE = 100
# arXiv asks for no more than 1 request per second; we use 3.5s to be safe.
ARXIV_RATE_LIMIT_DELAY = 3.5
ARXIV_TOTAL_TARGET = 1500

# Broad RAG-focused queries so we surface papers across cs.AI, cs.CL, cs.LG.
ARXIV_SEARCH_QUERIES = [
    'all:%22retrieval%20augmented%20generation%22',
    'all:%22retrieval-augmented%20generation%22',
    'all:RAG%20AND%20all:%22language%20model%22',
]

# ---------------------------------------------------------------------------
# Database table names
# ---------------------------------------------------------------------------
TABLE_PAPERS = "papers"
TABLE_SEARCH_QUERIES = "search_queries"
TABLE_EVALUATION = "evaluation_queries"
TABLE_RESULTS = "retrieval_results"

# ---------------------------------------------------------------------------
# Retrieval settings
# ---------------------------------------------------------------------------
TOP_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------------------------
N_EVAL_QUERIES_TARGET = 40

# ---------------------------------------------------------------------------
# Streamlit settings
# ---------------------------------------------------------------------------
APP_TITLE = "Research Paper Intelligence"
APP_PAGE_ICON = "📄"
