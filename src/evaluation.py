"""Retrieval evaluation module.

Runs both TF-IDF and semantic retrieval on a set of labeled queries and
computes Precision@5, Recall@5, Mean Reciprocal Rank (MRR), and retrieval
latency for each method. All metrics are calculated from actual experiments
— nothing is invented or hard-coded.

Usage outline (see ``if __name__ == "__main__"``):

1. Store evaluation queries + human relevance judgments in SQLite
   (database.add_evaluation_query / add_relevance_judgment).
2. Fit or load both retrieval models.
3. Call ``run_evaluation`` to obtain a per-query, per-method metrics table.
4. Persist results to the ``retrieval_results`` table.
"""

import time
from typing import Dict, List, Set

import pandas as pd

from config import DB_PATH, TOP_K, N_EVAL_QUERIES_TARGET
from database import (
    get_connection,
    add_evaluation_query,
    add_relevance_judgment,
    insert_retrieval_result,
    get_retrieval_results,
    TABLE_EVALUATION,
)
from tfidf_retrieval import TfidfRetrieval
from semantic_retrieval import SemanticRetrieval


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Precision@k = fraction of top-k retrieved items that are relevant."""
    if k == 0:
        return 0.0
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    n_relevant = sum(1 for pid in top_k if pid in relevant)
    return n_relevant / len(top_k)


def _recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Recall@k = fraction of all relevant items found in top-k."""
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    n_relevant = sum(1 for pid in top_k if pid in relevant)
    return n_relevant / len(relevant)


def _mrr(retrieved: List[str], relevant: Set[str]) -> float:
    """Mean Reciprocal Rank = 1 / rank of first relevant item (0 if none)."""
    for rank, pid in enumerate(retrieved, start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def _get_relevant_paper_ids(query_id: int, db_path: str = str(DB_PATH)) -> Set[str]:
    """Load human relevance judgments for one evaluation query."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT paper_id FROM relevance_judgments WHERE query_id = ? AND is_relevant = 1",
            (query_id,),
        ).fetchall()
        return {row["paper_id"] for row in rows}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------

def run_evaluation(
    tfidf_model: TfidfRetrieval,
    semantic_model: SemanticRetrieval,
    top_k: int = TOP_K,
    db_path: str = str(DB_PATH),
) -> pd.DataFrame:
    """Evaluate both retrieval methods on all labeled evaluation queries.

    For every evaluation query that has at least one relevance judgment, this
    runs TF-IDF and semantic retrieval, computes Precision@k, Recall@k, MRR,
    and latency, and returns a tidy DataFrame with one row per
    (query, method). Results are also written to the ``retrieval_results``
    table.

    Parameters
    ----------
    tfidf_model : TfidfRetrieval
        Fitted TF-IDF retrieval model.
    semantic_model : SemanticRetrieval
        Fitted semantic retrieval model.
    top_k : int
        Cutoff for Precision@k / Recall@k (default 5).
    db_path : str
        Path to the SQLite database.

    Returns
    -------
    pandas.DataFrame
        Columns: query_id, query_text, method, precision_at_k, recall_at_k,
        mrr, latency_ms, n_relevant_total, n_retrieved_relevant.
    """
    conn = get_connection(db_path)
    try:
        queries = pd.read_sql_query(
            f"SELECT query_id, query_text FROM {TABLE_EVALUATION}", conn
        )
    finally:
        conn.close()

    if queries.empty:
        return pd.DataFrame()

    rows: List[dict] = []

    for _, qrow in queries.iterrows():
        query_id = int(qrow["query_id"])
        query_text = qrow["query_text"]
        relevant = _get_relevant_paper_ids(query_id, db_path)
        if not relevant:
            # Skip queries with no human judgments — metrics are undefined.
            continue

        # --- TF-IDF -------------------------------------------------------
        t0 = time.perf_counter()
        tfidf_results = tfidf_model.search(query_text, top_k=top_k)
        tfidf_latency_ms = (time.perf_counter() - t0) * 1000.0
        tfidf_ids = [r["paper_id"] for r in tfidf_results]

        p_tfidf = _precision_at_k(tfidf_ids, relevant, top_k)
        r_tfidf = _recall_at_k(tfidf_ids, relevant, top_k)
        m_tfidf = _mrr(tfidf_ids, relevant)
        n_ret_tfidf = sum(1 for pid in tfidf_ids if pid in relevant)

        rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "method": "tfidf",
            "precision_at_k": p_tfidf,
            "recall_at_k": r_tfidf,
            "mrr": m_tfidf,
            "latency_ms": tfidf_latency_ms,
            "n_relevant_total": len(relevant),
            "n_retrieved_relevant": n_ret_tfidf,
            "top_ids": ";".join(tfidf_ids),
        })

        # --- Semantic -----------------------------------------------------
        t0 = time.perf_counter()
        semantic_results = semantic_model.search(query_text, top_k=top_k)
        semantic_latency_ms = (time.perf_counter() - t0) * 1000.0
        semantic_ids = [r["paper_id"] for r in semantic_results]

        p_sem = _precision_at_k(semantic_ids, relevant, top_k)
        r_sem = _recall_at_k(semantic_ids, relevant, top_k)
        m_sem = _mrr(semantic_ids, relevant)
        n_ret_sem = sum(1 for pid in semantic_ids if pid in relevant)

        rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "method": "semantic",
            "precision_at_k": p_sem,
            "recall_at_k": r_sem,
            "mrr": m_sem,
            "latency_ms": semantic_latency_ms,
            "n_relevant_total": len(relevant),
            "n_retrieved_relevant": n_ret_sem,
            "top_ids": ";".join(semantic_ids),
        })

        # --- Persist raw results -----------------------------------------
        for rank, r in enumerate(tfidf_results, start=1):
            insert_retrieval_result(
                query_id, "tfidf", r["paper_id"], rank, r["score"],
                tfidf_latency_ms / top_k, db_path,
            )
        for rank, r in enumerate(semantic_results, start=1):
            insert_retrieval_result(
                query_id, "semantic", r["paper_id"], rank, r["score"],
                semantic_latency_ms / top_k, db_path,
            )

    return pd.DataFrame(rows)


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-query metrics by method (mean ± std)."""
    if df.empty:
        return df
    group = df.groupby("method").agg(
        n_queries=("query_id", "count"),
        mean_precision=("precision_at_k", "mean"),
        std_precision=("precision_at_k", "std"),
        mean_recall=("recall_at_k", "mean"),
        std_recall=("recall_at_k", "std"),
        mean_mrr=("mrr", "mean"),
        std_mrr=("mrr", "std"),
        mean_latency_ms=("latency_ms", "mean"),
        std_latency_ms=("latency_ms", "std"),
    ).reset_index()
    return group


def setup_evaluation_queries(query_texts: List[str],
                             db_path: str = str(DB_PATH)) -> List[int]:
    """Store evaluation queries in the database. Returns their query_ids."""
    return [add_evaluation_query(q, db_path) for q in query_texts]


if __name__ == "__main__":
    print("Evaluation module loaded.")
    print("Use run_evaluation(tfidf_model, semantic_model) after labeling queries.")
