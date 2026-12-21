"""Semantic retrieval using sentence embeddings.

Uses the lightweight ``all-MiniLM-L6-v2`` Sentence Transformer model (~80 MB,
CPU-friendly) to embed paper titles + abstracts, then ranks documents by
cosine similarity computed with NumPy.

Design notes:
* Embeddings are computed once and stored locally as a NumPy array, so the
  Streamlit app does not re-encode the whole corpus on every launch.
* The model is downloaded once from Hugging Face (free, no API key required)
  and cached locally by sentence-transformers.
* Cosine similarity is computed via L2-normalized dot products in NumPy — no
  vector database needed for a corpus of this size.
"""

import os
from typing import List, Optional

import numpy as np
import pandas as pd

from config import DATA_DIR, EMBEDDING_MODEL, EMBEDDINGS_PATH, TOP_K
from cleaning import clean_papers

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - dependency error
    raise ImportError(
        "sentence-transformers is required for semantic retrieval. "
        "Install it with: pip install sentence-transformers"
    ) from exc

# Silence TensorFlow / tokenizers parallelism warnings where possible.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class SemanticRetrieval:
    """Semantic retrieval with sentence embeddings + NumPy cosine similarity."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.embeddings: Optional[np.ndarray] = None  # (n_docs, dim), L2-normalized
        self.papers: Optional[pd.DataFrame] = None
        self.is_fitted: bool = False

    def _load_model(self) -> SentenceTransformer:
        """Lazily load the Sentence Transformer model (downloads once)."""
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def fit(self, papers: Optional[pd.DataFrame] = None,
            save_embeddings: bool = True) -> "SemanticRetrieval":
        """Encode all paper ``search_text`` documents into embeddings.

        Parameters
        ----------
        papers : pandas.DataFrame, optional
            Cleaned papers DataFrame. If ``None``, loads and cleans from SQLite.
        save_embeddings : bool
            Whether to persist embeddings to ``EMBEDDINGS_PATH``.

        Returns
        -------
        self
        """
        if papers is None:
            papers = clean_papers()
        self.papers = papers.reset_index(drop=True)

        model = self._load_model()
        texts = self.papers["search_text"].astype(str).tolist()

        # Encode in batches to keep memory usage modest on an 8 GB laptop.
        raw_embeddings = model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        self.embeddings = np.asarray(raw_embeddings, dtype=np.float32)
        # Embeddings come L2-normalized from the model when
        # normalize_embeddings=True; re-normalize defensively.
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = self.embeddings / norms

        self.is_fitted = True

        if save_embeddings:
            np.save(str(EMBEDDINGS_PATH), self.embeddings)
            # Store paper order alongside so we can align embeddings to rows.
            order_path = DATA_DIR / "embedding_paper_ids.npy"
            np.save(str(order_path), self.papers["paper_id"].to_numpy())

        return self

    @classmethod
    def load(cls, model_name: str = EMBEDDING_MODEL,
             embeddings_path: Optional[str] = None,
             papers: Optional[pd.DataFrame] = None) -> "SemanticRetrieval":
        """Load previously saved embeddings and align to papers."""
        emb_path = embeddings_path or str(EMBEDDINGS_PATH)
        embeddings = np.load(emb_path)

        if papers is None:
            papers = clean_papers()

        # Align embeddings to the current paper order using stored paper IDs.
        order_path = DATA_DIR / "embedding_paper_ids.npy"
        if order_path.exists():
            saved_ids = np.load(order_path, allow_pickle=True)
            id_to_row = {pid: i for i, pid in enumerate(papers["paper_id"].to_numpy())}
            ordered = np.full((len(papers), embeddings.shape[1]), 0.0, dtype=np.float32)
            ok = True
            for i, pid in enumerate(saved_ids):
                row = id_to_row.get(pid)
                if row is None:
                    ok = False
                    break
                ordered[row] = embeddings[i]
            if ok:
                embeddings = ordered

        instance = cls(model_name=model_name)
        instance.embeddings = embeddings
        instance.papers = papers.reset_index(drop=True)
        instance.is_fitted = True
        return instance

    def search(self, query: str, top_k: int = TOP_K) -> List[dict]:
        """Return the top-K most semantically similar papers for a query.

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

        model = self._load_model()
        query_emb = model.encode([query], convert_to_numpy=True,
                                 normalize_embeddings=True)
        query_emb = np.asarray(query_emb, dtype=np.float32).flatten()
        query_emb = query_emb / (np.linalg.norm(query_emb) or 1.0)

        # Cosine similarity = dot product of L2-normalized vectors.
        similarities = self.embeddings @ query_emb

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
    model = SemanticRetrieval()
    model.fit()
    print(f"\nSemantic model fitted on {len(model.papers)} papers.")
    print(f"Embedding shape: {model.embeddings.shape}")

    # Smoke test with a RAG query.
    results = model.search("how does retrieval augmented generation reduce hallucination", top_k=3)
    print("\nSmoke test results:")
    for r in results:
        print(f"  #{r['rank']} score={r['score']:.4f} | {r['title'][:80]}")
