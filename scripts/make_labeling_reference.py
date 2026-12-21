"""Generate a human-readable labeling reference file for evaluation queries.

For each of the 40 evaluation queries, lists the top-5 candidate papers from
both TF-IDF and semantic retrieval with their scores, so you can mark which
are relevant (ground truth).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from database import get_connection, DB_PATH, TABLE_EVALUATION
from tfidf_retrieval import TfidfRetrieval
from semantic_retrieval import SemanticRetrieval
import pandas as pd


def main() -> None:
    conn = get_connection(DB_PATH)
    queries = pd.read_sql_query(f"SELECT query_id, query_text FROM {TABLE_EVALUATION}", conn)
    conn.close()

    tfidf = TfidfRetrieval.load()
    semantic = SemanticRetrieval.load()

    lines = []
    lines.append("RAG EVALUATION QUERIES — LABELING REFERENCE")
    lines.append("=" * 95)
    lines.append("")
    lines.append("For each query, decide which listed papers are RELEVANT.")
    lines.append("Relevant = the paper meaningfully addresses the query.")
    lines.append("")
    lines.append("Send me labels in this format:")
    lines.append("  query_id <N>: relevant paper_ids = <id1>, <id2>, ...")
    lines.append("  (or 'none' if no listed paper is relevant)")
    lines.append("")

    for _, row in queries.iterrows():
        qid = int(row["query_id"])
        qtext = row["query_text"]
        lines.append("-" * 95)
        lines.append(f"[query_id {qid}] {qtext}")
        lines.append("-" * 95)

        tfidf_res = tfidf.search(qtext, top_k=5)
        sem_res = semantic.search(qtext, top_k=5)

        lines.append("  TF-IDF top-5:")
        for r in tfidf_res:
            lines.append(
                f"    #{r['rank']} [{r['paper_id']}] score={r['score']:.3f} | "
                f"{r['title'][:100]}"
            )
        lines.append("  Semantic top-5:")
        for r in sem_res:
            lines.append(
                f"    #{r['rank']} [{r['paper_id']}] score={r['score']:.3f} | "
                f"{r['title'][:100]}"
            )
        lines.append("")

    out_path = Path("data") / "evaluation_labeling_reference.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote labeling reference to {out_path} ({len(queries)} queries).")


if __name__ == "__main__":
    main()
