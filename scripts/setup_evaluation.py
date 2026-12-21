"""Setup evaluation queries and show candidate papers for manual labeling.

Adds 40 natural-language RAG research queries to the database, then for each
query displays the top-5 candidates from both TF-IDF and semantic retrieval
so you can mark which papers are relevant (ground truth).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from database import add_evaluation_query, get_connection, DB_PATH
from tfidf_retrieval import TfidfRetrieval
from semantic_retrieval import SemanticRetrieval

EVAL_QUERIES = [
    "What is retrieval-augmented generation and how does it work?",
    "How does RAG reduce hallucination in large language models?",
    "Dense passage retrieval for RAG systems",
    "Retrieval-augmented generation for open-domain question answering",
    "Evaluating RAG systems metrics and benchmarks",
    "RAG for medical domain question answering",
    "Long-context retrieval-augmented generation",
    "Hybrid sparse-dense retrieval for RAG",
    "RAG with knowledge graphs",
    "Self-RAG self-reflective retrieval-augmented generation",
    "Corrective RAG CRAG for improving retrieval quality",
    "RAG for code generation and programming assistance",
    "Retrieval-augmented fine-tuning of language models",
    "Multi-hop reasoning with retrieval-augmented generation",
    "RAG for legal document analysis",
    "FastRAG efficient retrieval-augmented generation",
    "Retrieval-augmented generation with reranking",
    "RAG for factuality and knowledge-intensive tasks",
    "Retrieval-augmented generation for dialogue systems",
    "Query expansion techniques for RAG retrieval",
    "RAG evaluation with RAGAS framework",
    "Retrieval-augmented generation with multiple documents",
    "RAG for scientific literature search",
    "Retrieval-augmented generation privacy and data leakage",
    "Adaptive retrieval-augmented generation",
    "RAG for multimodal vision-language tasks",
    "Retrieval-augmented generation with citations and attribution",
    "Comparative study RAG vs fine-tuning for knowledge injection",
    "Retrieval-augmented generation for low-resource languages",
    "RAG with re-ranker cross-encoders",
    "Retrieval-augmented generation for tabular data",
    "RAG latency and throughput optimization",
    "Retrieval-augmented generation for news and temporal QA",
    "RAG for enterprise knowledge bases",
    "Retrieval-augmented generation robustness to noisy retrieval",
    "RAG for mathematical reasoning",
    "Retrieval-augmented generation with query routing",
    "RAG for product recommendation",
    "Retrieval-augmented generation with user feedback",
    "Limitations and failure modes of retrieval-augmented generation",
]


def show_candidates(query: str, tfidf: TfidfRetrieval, semantic: SemanticRetrieval):
    """Print top-5 candidates from both methods for one query."""
    print(f"\n{'='*95}")
    print(f"QUERY: {query}")
    print(f"{'='*95}")

    tfidf_res = tfidf.search(query, top_k=5)
    sem_res = semantic.search(query, top_k=5)

    print("\n--- TF-IDF top-5 ---")
    for r in tfidf_res:
        print(f"  #{r['rank']} [{r['paper_id']}] score={r['score']:.3f} | {r['title'][:90]}")

    print("\n--- Semantic top-5 ---")
    for r in sem_res:
        print(f"  #{r['rank']} [{r['paper_id']}] score={r['score']:.3f} | {r['title'][:90]}")


def main() -> None:
    # 1. Store evaluation queries.
    ids = [add_evaluation_query(q) for q in EVAL_QUERIES]
    print(f"Stored {len(ids)} evaluation queries in the database.")

    # 2. Load models.
    print("\nLoading TF-IDF model...")
    tfidf = TfidfRetrieval.load()
    print("Loading semantic model...")
    semantic = SemanticRetrieval.load()

    # 3. Show candidates for labeling.
    for q in EVAL_QUERIES:
        show_candidates(q, tfidf, semantic)

    print("\n" + "=" * 95)
    print("LABELING INSTRUCTIONS")
    print("=" * 95)
    print("For each query above, decide which of the listed papers are relevant.")
    print("Then send me a list like:")
    print("  query_id 3: relevant paper_ids = 2305.12345, 2401.67890")
    print("I will store your judgments and run the full evaluation.")


if __name__ == "__main__":
    main()
