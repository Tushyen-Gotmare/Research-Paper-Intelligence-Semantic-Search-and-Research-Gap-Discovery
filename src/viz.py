"""Visualization module for retrieval experiment results.

Creates charts comparing TF-IDF vs semantic retrieval:

1. Method comparison bar chart (precision, recall, MRR, latency)
2. Query-level performance (grouped bar chart per metric)
3. Retrieval latency comparison
4. Success/failure cases (queries where one method clearly wins/loses)

All charts are computed from actual experiment results stored in SQLite —
nothing is invented or hard-coded.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import DATA_DIR, NOTEBOOKS_DIR
from evaluation import aggregate_metrics
from database import get_retrieval_results, DB_PATH

# Output directory for charts
FIG_DIR = DATA_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent styling
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12


def _save_fig(fig, name: str) -> str:
    """Save a figure to the figures directory and return the path."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_method_comparison(df: pd.DataFrame | None = None) -> str:
    """Bar chart comparing mean metrics between TF-IDF and semantic.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        Per-query results. If None, loads from SQLite.

    Returns
    -------
    str
        Path to the saved figure.
    """
    if df is None:
        df = get_retrieval_results(DB_PATH)

    agg = aggregate_metrics(df)

    metrics = ["mean_precision", "mean_recall", "mean_mrr"]
    labels = ["Precision@5", "Recall@5", "MRR"]

    x = np.arange(len(metrics))
    width = 0.35

    tfidf_vals = agg[agg["method"] == "tfidf"][metrics].values.flatten()
    sem_vals = agg[agg["method"] == "semantic"][metrics].values.flatten()

    fig, ax = plt.subplots()
    ax.bar(x - width / 2, tfidf_vals, width, label="TF-IDF", color="#4c78a8")
    ax.bar(x + width / 2, sem_vals, width, label="Semantic", color="#f58518")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Score")
    ax.set_title("TF-IDF vs Semantic Retrieval — Mean Metrics")
    ax.legend()
    ax.set_ylim(0, 1)

    # Annotate values
    for i, v in enumerate(tfidf_vals):
        ax.text(i - width / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    for i, v in enumerate(sem_vals):
        ax.text(i + width / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    return _save_fig(fig, "method_comparison.png")


def plot_latency_comparison(df: pd.DataFrame | None = None) -> str:
    """Bar chart comparing mean retrieval latency between methods.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        Per-query results. If None, loads from SQLite.

    Returns
    -------
    str
        Path to the saved figure.
    """
    if df is None:
        df = get_retrieval_results(DB_PATH)

    agg = aggregate_metrics(df)

    fig, ax = plt.subplots()
    methods = agg["method"].tolist()
    latencies = agg["mean_latency_ms"].tolist()
    colors = ["#4c78a8", "#f58518"]

    bars = ax.bar(methods, latencies, color=colors, width=0.5)
    ax.set_ylabel("Mean Latency (ms)")
    ax.set_title("Retrieval Latency Comparison")

    for bar, v in zip(bars, latencies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(latencies) * 0.02,
            f"{v:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    return _save_fig(fig, "latency_comparison.png")


def plot_query_level_performance(df: pd.DataFrame | None = None) -> str:
    """Grouped bar chart of Precision@5 per query, by method.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        Per-query results. If None, loads from SQLite.

    Returns
    -------
    str
        Path to the saved figure.
    """
    if df is None:
        df = get_retrieval_results(DB_PATH)

    pivot = df.pivot(index="query_id", columns="method", values="precision_at_k")
    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(pivot))
    width = 0.35

    ax.bar(
        x - width / 2,
        pivot["tfidf"].values,
        width,
        label="TF-IDF",
        color="#4c78a8",
    )
    ax.bar(
        x + width / 2,
        pivot["semantic"].values,
        width,
        label="Semantic",
        color="#f58518",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{qid}" for qid in pivot.index])
    ax.set_ylabel("Precision@5")
    ax.set_title("Query-Level Precision@5 by Method")
    ax.legend()
    ax.set_ylim(0, 1)

    return _save_fig(fig, "query_level_performance.png")


def plot_success_failure_cases(df: pd.DataFrame | None = None) -> str:
    """Highlight queries where one method clearly outperforms the other.

    A "win" is defined as a difference in Precision@5 >= 0.2 between methods.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        Per-query results. If None, loads from SQLite.

    Returns
    -------
    str
        Path to the saved figure.
    """
    if df is None:
        df = get_retrieval_results(DB_PATH)

    pivot = df.pivot(index="query_id", columns="method", values="precision_at_k")
    pivot["diff"] = pivot["semantic"] - pivot["tfidf"]
    pivot = pivot.sort_values("diff", ascending=False)

    # Label cases
    def label_case(diff):
        if diff >= 0.2:
            return "Semantic wins"
        elif diff <= -0.2:
            return "TF-IDF wins"
        else:
            return "Tie / small diff"

    pivot["case"] = pivot["diff"].apply(label_case)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = pivot["case"].map(
        {"Semantic wins": "#f58518", "TF-IDF wins": "#4c78a8", "Tie / small diff": "#e0e0e0"}
    )
    bars = ax.bar(
        [f"Q{qid}" for qid in pivot.index],
        pivot["diff"].values,
        color=colors,
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Semantic Precision@5 − TF-IDF Precision@5")
    ax.set_title("Success/Failure Cases: Where One Method Wins")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#f58518", label="Semantic wins (+>=0.2)"),
            plt.Rectangle((0, 0), 1, 1, color="#4c78a8", label="TF-IDF wins (<=-0.2)"),
            plt.Rectangle((0, 0), 1, 1, color="#e0e0e0", label="Tie / small diff"),
        ]
    )
    plt.xticks(rotation=45)

    return _save_fig(fig, "success_failure_cases.png")


def generate_all_visualizations(df: pd.DataFrame | None = None) -> list[str]:
    """Generate all visualization figures. Returns list of saved file paths."""
    if df is None:
        from evaluation import run_evaluation
        from tfidf_retrieval import TfidfRetrieval
        from semantic_retrieval import SemanticRetrieval

        tfidf = TfidfRetrieval.load()
        semantic = SemanticRetrieval.load()
        df = run_evaluation(tfidf, semantic)

    paths = []
    paths.append(plot_method_comparison(df))
    paths.append(plot_latency_comparison(df))
    paths.append(plot_query_level_performance(df))
    paths.append(plot_success_failure_cases(df))
    return paths


if __name__ == "__main__":
    paths = generate_all_visualizations()
    print("Generated visualizations:")
    for p in paths:
        print(f"  {p}")
