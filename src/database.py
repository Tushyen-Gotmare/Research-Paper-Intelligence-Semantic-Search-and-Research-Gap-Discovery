"""SQLite database module for storing papers, queries, and experiment results.

Schema (kept simple but extensible):

papers
  paper_id TEXT PRIMARY KEY,
  title TEXT,
  abstract TEXT,
  authors TEXT,
  published_date TEXT,
  updated_date TEXT,
  categories TEXT,
  paper_url TEXT,
  created_at TEXT

search_queries
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  query_text TEXT NOT NULL,
  method TEXT,
  timestamp TEXT

evaluation_queries
  query_id INTEGER PRIMARY KEY AUTOINCREMENT,
  query_text TEXT NOT NULL UNIQUE

relevance_judgments
  query_id INTEGER,
  paper_id TEXT,
  is_relevant INTEGER,   -- 0 = not relevant, 1 = relevant
  PRIMARY KEY (query_id, paper_id),
  FOREIGN KEY (query_id) REFERENCES evaluation_queries(query_id),
  FOREIGN KEY (paper_id) REFERENCES papers(paper_id)

retrieval_results
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  query_id INTEGER,
  method TEXT,           -- 'tfidf' or 'semantic'
  paper_id TEXT,
  rank INTEGER,
  score REAL,
  latency_ms REAL,
  FOREIGN KEY (query_id) REFERENCES evaluation_queries(query_id),
  FOREIGN KEY (paper_id) REFERENCES papers(paper_id)
"""

import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from config import (
    DB_PATH,
    TABLE_PAPERS,
    TABLE_SEARCH_QUERIES,
    TABLE_EVALUATION,
    TABLE_RESULTS,
)


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a connection to the SQLite database.

    ``check_same_thread=False`` lets Streamlit (which may run callbacks on
    different threads) use the same connection safely enough for this MVP.
    """
    path = db_path or str(DB_PATH)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create all tables if they do not already exist."""
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE_PAPERS} (
                paper_id TEXT PRIMARY KEY,
                title TEXT,
                abstract TEXT,
                authors TEXT,
                published_date TEXT,
                updated_date TEXT,
                categories TEXT,
                paper_url TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS {TABLE_SEARCH_QUERIES} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                method TEXT,
                timestamp TEXT
            );

            CREATE TABLE IF NOT EXISTS {TABLE_EVALUATION} (
                query_id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS relevance_judgments (
                query_id INTEGER,
                paper_id TEXT,
                is_relevant INTEGER,
                PRIMARY KEY (query_id, paper_id),
                FOREIGN KEY (query_id) REFERENCES {TABLE_EVALUATION}(query_id),
                FOREIGN KEY (paper_id) REFERENCES {TABLE_PAPERS}(paper_id)
            );

            CREATE TABLE IF NOT EXISTS {TABLE_RESULTS} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id INTEGER,
                method TEXT,
                paper_id TEXT,
                rank INTEGER,
                score REAL,
                latency_ms REAL,
                FOREIGN KEY (query_id) REFERENCES {TABLE_EVALUATION}(query_id),
                FOREIGN KEY (paper_id) REFERENCES {TABLE_PAPERS}(paper_id)
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def insert_papers(papers: List[Dict], db_path: Optional[str] = None) -> int:
    """Insert papers into the database, skipping duplicates by paper_id.

    Returns the number of newly inserted rows.
    """
    if not papers:
        return 0

    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        inserted = 0
        now = datetime.now(timezone.utc).isoformat()
        for paper in papers:
            try:
                cur.execute(
                    f"""
                    INSERT OR IGNORE INTO {TABLE_PAPERS}
                    (paper_id, title, abstract, authors, published_date,
                     updated_date, categories, paper_url, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper.get("paper_id"),
                        paper.get("title"),
                        paper.get("abstract"),
                        paper.get("authors"),
                        paper.get("published_date"),
                        paper.get("updated_date"),
                        paper.get("categories"),
                        paper.get("paper_url"),
                        now,
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
            except sqlite3.IntegrityError:
                # Duplicate paper_id — skip.
                continue
        conn.commit()
        return inserted
    finally:
        conn.close()


def get_all_papers(db_path: Optional[str] = None) -> pd.DataFrame:
    """Return all papers as a pandas DataFrame."""
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {TABLE_PAPERS}", conn)
    finally:
        conn.close()
    return df


def get_paper_count(db_path: Optional[str] = None) -> int:
    """Return the total number of papers stored."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(f"SELECT COUNT(*) AS c FROM {TABLE_PAPERS}")
        row = cur.fetchone()
        return row["c"] if row else 0
    finally:
        conn.close()


def log_search_query(query_text: str, method: Optional[str] = None,
                     db_path: Optional[str] = None) -> int:
    """Record a user search query. Returns the new row id."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            f"INSERT INTO {TABLE_SEARCH_QUERIES} (query_text, method, timestamp) VALUES (?, ?, ?)",
            (query_text, method, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def add_evaluation_query(query_text: str, db_path: Optional[str] = None) -> int:
    """Add an evaluation query. Returns its query_id (existing id if duplicate)."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            f"INSERT OR IGNORE INTO {TABLE_EVALUATION} (query_text) VALUES (?)",
            (query_text,),
        )
        conn.commit()
        if cur.lastrowid:
            return cur.lastrowid
        # Query already existed — fetch its id.
        row = conn.execute(
            f"SELECT query_id FROM {TABLE_EVALUATION} WHERE query_text = ?",
            (query_text,),
        ).fetchone()
        return row["query_id"] if row else -1
    finally:
        conn.close()


def add_relevance_judgment(query_id: int, paper_id: str, is_relevant: int,
                           db_path: Optional[str] = None) -> None:
    """Record a human relevance judgment for one (query, paper) pair."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO relevance_judgments (query_id, paper_id, is_relevant)
            VALUES (?, ?, ?)
            """,
            (query_id, paper_id, int(is_relevant)),
        )
        conn.commit()
    finally:
        conn.close()


def insert_retrieval_result(query_id: int, method: str, paper_id: str, rank: int,
                            score: float, latency_ms: float,
                            db_path: Optional[str] = None) -> None:
    """Store a single retrieval result from an experiment run."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            f"""
            INSERT INTO {TABLE_RESULTS}
            (query_id, method, paper_id, rank, score, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (query_id, method, paper_id, rank, score, latency_ms),
        )
        conn.commit()
    finally:
        conn.close()


def get_retrieval_results(method: Optional[str] = None,
                          db_path: Optional[str] = None) -> pd.DataFrame:
    """Return retrieval experiment results, optionally filtered by method."""
    conn = get_connection(db_path)
    try:
        if method:
            df = pd.read_sql_query(
                f"SELECT * FROM {TABLE_RESULTS} WHERE method = ?", conn,
                params=(method,),
            )
        else:
            df = pd.read_sql_query(f"SELECT * FROM {TABLE_RESULTS}", conn)
    finally:
        conn.close()
    return df


if __name__ == "__main__":
    init_db()
    print("Database initialized at", DB_PATH)
    print("Paper count:", get_paper_count())
