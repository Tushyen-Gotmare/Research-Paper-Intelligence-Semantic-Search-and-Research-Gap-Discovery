"""Traditional keyword retrieval baseline using TF-IDF + cosine similarity.

This module implements the baseline retrieval approach for the research
experiment. It:

1. Vectorizes cleaned paper ``search_text`` with scikit-learn
   ``TfidfVectorizer``.
2. Transforms a user query into the same TF-IDF space.
3. Computes cosine similarity between the query and every paper.
4. Returns the top-K papers with relevance scores.

The fitted vectorizer and document matrix are persisted to disk so the
Streamlit app does not need to re-vectorize on every launch.
"""

import pickle
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import DB_PATH, DATA_DIR, TOP_K
from cleaning import clean_papers

# Persistence paths for the fitted baseline.
VECTORIZER_PATH = DATA_DIR / "tfidf_vectorizer.pkl"
MATRIX_PATH = DATA_DIR / "tfidf_matrix.pkl"


class TfidfRetrieval:
    """TF-IDF keyword retrieval baseline."""

    def __init__(self) -> None:
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix: Optional[np.ndarray] = None
        self.papers: Optional[pd.DataFrame] = None
        self.is_fitted: bool = False

    def fit(self, papers: Optional[pd.DataFrame] = None) -> "TfidfRetrieval":
        """Fit the vectorizer on the paper corpus.

        Parameters
        ----------
        papers : pandas.DataFrame, optional
            Cleaned papers DataFrame (with ``search_text``). If ``None``,
            loads and cleans from SQLite.

        Returns
        -------
        self
        """
        if papers is None:
            papers = clean_papers()
        self.papers = papers.reset_index(drop=True)

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),          # unigrams + bigrams capture phrases
            max_df=0.85,                 # ignore overly common terms
            min_df=2,                    # ignore terms in < 2 docs
            sublinear_tf=True,           # dampen term frequency
        )
        self.matrix = self.vectorizer.fit_transform(self.papers["search_text"])
        self.is_fitted = True
        return self

    def save(self, vectorizer_path: Optional[str] = None,
             matrix_path: Optional[str] = None) -> None:
        """Persist the fitted vectorizer and document matrix."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        vec_path = vectorizer_path or str(VECTORIZER_PATH)
        mat_path = matrix_path or str(MATRIX_PATH)
        with open(vec_path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(mat_path, "wb") as f:
            pickle.dump(self.matrix, f)

    @classmethod
    def load(cls, vectorizer_path: Optional[str] = None,
             matrix_path: Optional[str] = None,
             papers: Optional[pd.DataFrame] = None) -> "TfidfRetrieval":
        """Load a previously fitted model from disk."""
        vec_path = vectorizer_path or str(VECTORIZER_PATH)
        mat_path = matrix_path or str(MATRIX_PATH)
        with open(vec_path, "rb") as f:
            vectorizer = pickle.load(f)
        with open(mat_path, "rb") as f:
            matrix = pickle.load(f)

        if papers is None:
            papers = clean_papers()

        instance = cls()
        instance.vectorizer = vectorizer
        instance.matrix = matrix
        instance.papers = papers.reset_index(drop=True)
        instance.is_fitted = True
        return instance

    def search(self, query: str, top_k: int = TOP_K) -> List[dict]:
        """Return the top-K most similar papers for a query.

        Parameters
        ----------
        query : str
            Natural-language search query.
        top_k : int
            Number of results to return.

        Returns
        -------
        list of dict
            Each dict contains paper metadata plus ``score`` (cosine
            similarity) and ``rank``.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() or load() first.")

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.matrix).flatten()

        top_k = min(top_k, len(self.papers))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results: List[dict] = []
        for rank, idx in enumerate(top_indices, start=1):
            paper = self.papers.iloc[idx]
            results.append({
                "rank": rank,
                "score": float(similarities[idx]),
                "paper_id": paper["paper_id"],
                "title": paper["title"],
                "abstract": paper["abstract"],
                "authors": paper["authors"],
                "published_date": paper["published_date"],
                "updated_date": paper["updated_date"],
                "categories": paper["categories"],
                "paper_url": paper["paper_url"],
            })
        return results


if __name__ == "__main__":
    model = TfidfRetrieval()
    model.fit()
    model.save()
    print(f"TF-IDF baseline fitted on {len(model.papers)} papers.")
    print(f"Matrix shape: {model.matrix.shape}")

    # Smoke test with a RAG query.
    results = model.search("how does retrieval augmented generation reduce hallucination", top_k=3)
    print("\nSmoke test results:")
    for r in results:
        print(f"  #{r['rank']} score={r['score']:.4f} | {r['title'][:80]}")
