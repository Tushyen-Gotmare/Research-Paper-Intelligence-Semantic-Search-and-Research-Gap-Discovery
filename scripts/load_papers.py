"""One-time load script: collect RAG papers from arXiv and store in SQLite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_collection import collect_rag_papers
from database import insert_papers, get_paper_count

if __name__ == "__main__":
    print("Collecting papers from arXiv...")
    papers = collect_rag_papers()
    print(f"Collected {len(papers)} papers.")

    print("Inserting into SQLite...")
    inserted = insert_papers(papers)
    print(f"Inserted {inserted} new papers.")

    print(f"Total papers in database: {get_paper_count()}")
