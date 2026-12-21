"""Data cleaning and preprocessing module.

Prepares raw paper records for retrieval. Key design choices:

* Text is normalized (whitespace collapsed, stripped) but NOT aggressively
  lowercased or stemmed, so scientific terminology and acronyms
  (e.g. "RAG", "BERT", "LLM", "cs.AI") survive intact.
* Missing values are handled defensively.
* A combined ``search_text`` field (title + abstract) is produced for both
  TF-IDF and semantic retrieval.
"""

import re
from typing import Optional

import pandas as pd

from config import DB_PATH
from database import get_all_papers

# Scientific tokens worth preserving exactly as-is (case-sensitive).
# These are kept as a reference; cleaning does not strip them.
_PRESERVE_TOKENS = {"RAG", "LLM", "BERT", "GPT", "NLP", "AI", "ML", "DL", "RL"}


def _clean_text(text: Optional[str]) -> str:
    """Normalize a single text field without destroying terminology.

    Operations:
      1. Treat None / non-string as empty string.
      2. Collapse runs of whitespace (including newlines) to a single space.
      3. Strip leading/trailing whitespace.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_papers(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Clean paper records and build a combined ``search_text`` column.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        Raw papers DataFrame. If ``None``, loads from SQLite.

    Returns
    -------
    pandas.DataFrame
        Cleaned papers with columns:
        paper_id, title, abstract, authors, published_date, updated_date,
        categories, paper_url, search_text
    """
    if df is None:
        df = get_all_papers(DB_PATH)

    df = df.copy()

    # --- Handle missing values defensively -------------------------------
    text_cols = ["title", "abstract", "authors", "categories", "paper_url"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    if "published_date" in df.columns:
        df["published_date"] = df["published_date"].fillna("")
    if "updated_date" in df.columns:
        df["updated_date"] = df["updated_date"].fillna("")

    # --- Clean text fields ----------------------------------------------
    for col in ["title", "abstract", "authors", "categories"]:
        if col in df.columns:
            df[col] = df[col].apply(_clean_text)

    # --- Build combined search text (title + abstract) ------------------
    # Weight the title by repeating it once so title matches carry more
    # signal in both TF-IDF and semantic similarity.
    title = df["title"].astype(str)
    abstract = df["abstract"].astype(str)
    df["search_text"] = (title + " " + title + " " + abstract).apply(_clean_text)

    # Ensure every paper has a usable search document.
    df = df[df["search_text"].str.len() > 0].copy()
    df = df.reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = clean_papers()
    print("Cleaned papers:", len(df))
    print("Columns:", list(df.columns))
    print("Missing search_text:", int(df["search_text"].isna().sum()))
    print()
    print("Example search_text (first 300 chars):")
    print(df.loc[0, "search_text"][:300])
