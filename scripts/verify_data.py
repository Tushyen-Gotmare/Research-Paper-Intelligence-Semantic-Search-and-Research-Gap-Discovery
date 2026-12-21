"""Verify data quality of papers stored in SQLite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from database import get_all_papers, get_paper_count
import pandas as pd


def main() -> None:
    df = get_all_papers()
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print()
    print("Duplicate paper_ids:", int(df["paper_id"].duplicated().sum()))
    print("Missing titles:", int(df["title"].isna().sum()))
    print("Missing abstracts:", int(df["abstract"].isna().sum()))
    print("Missing authors:", int(df["authors"].isna().sum()))
    print()
    print("Abstract length stats:")
    print(df["abstract"].str.len().describe())
    print()
    print("Top categories:")
    cats = df["categories"].str.split("; ").explode().value_counts()
    print(cats.head(10))
    print()
    print("Sample papers:")
    print(df[["paper_id", "title", "published_date", "categories"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
