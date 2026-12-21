"""Data collection module for fetching research papers from the arXiv API.

Collects RAG-focused papers with pagination, rate-limit handling, and
de-duplication by arXiv ID. Designed to be reproducible: given the same
queries and target count it produces the same dataset (up to new papers
being added to arXiv between runs).
"""

import re
import sys
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

# Allow running this module directly (`python src/data_collection.py`) as well
# as importing it as part of the `src` package.
sys.path.insert(0, str(__file__.rpartition("\\")[0]) if "\\" in __file__ else str(__file__.rpartition("/")[0]))

from config import (  # noqa: E402  (import after path manipulation)
    ARXIV_API_URL,
    ARXIV_MAX_RESULTS_PER_PAGE,
    ARXIV_RATE_LIMIT_DELAY,
    ARXIV_SEARCH_QUERIES,
    ARXIV_TOTAL_TARGET,
)

# Atom + arXiv XML namespaces used in arXiv API responses.
_NS = {
    "ns": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def build_arxiv_url(search_query: str, start: int, max_results: int) -> str:
    """Build an arXiv API query URL.

    Parameters
    ----------
    search_query : str
        arXiv search query (already URL-encoded).
    start : int
        Offset for pagination.
    max_results : int
        Number of results to request on this page.

    Returns
    -------
    str
        Full arXiv API URL.
    """
    params = {
        "search_query": search_query,
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    query_string = "&".join(f"{key}={value}" for key, value in params.items())
    return f"{ARXIV_API_URL}?{query_string}"


def parse_arxiv_entry(entry: ET.Element, ns: Dict[str, str]) -> Optional[Dict]:
    """Parse a single arXiv ``<entry>`` element into a paper dictionary.

    Returns ``None`` if the entry cannot be parsed (e.g. missing id), so the
    caller can skip malformed records without crashing the whole collection.
    """
    try:
        id_el = entry.find("ns:id", ns)
        if id_el is None or not id_el.text:
            return None
        paper_id = id_el.text.strip().split("/abs/")[-1]
        # Strip arXiv version suffix (e.g. "2612.30830v1" -> "2612.30830") so
        # different versions of the same paper are treated as one record.
        paper_id = re.sub(r"v\d+$", "", paper_id)

        title_el = entry.find("ns:title", ns)
        title = " ".join(title_el.text.split()) if title_el is not None and title_el.text else ""

        summary_el = entry.find("ns:summary", ns)
        abstract = (
            " ".join(summary_el.text.split())
            if summary_el is not None and summary_el.text
            else ""
        )

        authors: List[str] = []
        for author in entry.findall("ns:author", ns):
            name_el = author.find("ns:name", ns)
            if name_el is not None and name_el.text:
                authors.append(" ".join(name_el.text.split()))

        published_el = entry.find("ns:published", ns)
        published = published_el.text.strip() if published_el is not None and published_el.text else ""

        updated_el = entry.find("ns:updated", ns)
        updated = updated_el.text.strip() if updated_el is not None and updated_el.text else ""

        categories: List[str] = []
        for category in entry.findall("ns:category", ns):
            term = category.get("term")
            if term:
                categories.append(term)

        link_el = entry.find("ns:link", ns)
        paper_url = link_el.get("href") if link_el is not None else ""

        return {
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "authors": "; ".join(authors),
            "published_date": published,
            "updated_date": updated,
            "categories": "; ".join(categories),
            "paper_url": paper_url,
        }
    except Exception as exc:  # noqa: BLE001  (skip bad entries gracefully)
        print(f"Warning: failed to parse an arXiv entry: {exc}")
        return None


def fetch_arxiv_page(search_query: str, start: int, max_results: int) -> List[Dict]:
    """Fetch a single page of results from the arXiv API.

    Parameters
    ----------
    search_query : str
        arXiv search query (already URL-encoded).
    start : int
        Offset for pagination.
    max_results : int
        Number of results to request on this page.

    Returns
    -------
    list of dict
        Parsed paper dictionaries from this page.
    """
    url = build_arxiv_url(search_query, start, max_results)
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Error fetching arXiv page (start={start}): {exc}")
        return []

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as exc:
        print(f"Error parsing XML response: {exc}")
        return []

    entries = root.findall("ns:entry", _NS)
    papers: List[Dict] = []
    for entry in entries:
        paper = parse_arxiv_entry(entry, _NS)
        if paper is not None:
            papers.append(paper)

    return papers


def collect_rag_papers(target: int = ARXIV_TOTAL_TARGET) -> List[Dict]:
    """Collect RAG papers from arXiv across multiple search queries.

    Paginates through results, respects arXiv rate limits, and de-duplicates
    by arXiv ID so the same paper is never stored twice.

    Parameters
    ----------
    target : int
        Desired number of unique papers to collect.

    Returns
    -------
    list of dict
        Collected paper dictionaries (at most ``target`` entries).
    """
    seen_ids: set = set()
    papers: List[Dict] = []

    for query in ARXIV_SEARCH_QUERIES:
        if len(papers) >= target:
            break

        start = 0
        while len(papers) < target:
            page = fetch_arxiv_page(query, start, ARXIV_MAX_RESULTS_PER_PAGE)
            if not page:
                break

            new_papers = 0
            for paper in page:
                if paper["paper_id"] not in seen_ids:
                    seen_ids.add(paper["paper_id"])
                    papers.append(paper)
                    new_papers += 1

            print(
                f"Query '{query}': start={start}, "
                f"fetched={len(page)}, new={new_papers}, total={len(papers)}"
            )

            # Fewer results than requested means we reached the end for this query.
            if len(page) < ARXIV_MAX_RESULTS_PER_PAGE:
                break

            start += ARXIV_MAX_RESULTS_PER_PAGE
            time.sleep(ARXIV_RATE_LIMIT_DELAY)

        if len(papers) >= target:
            break

        time.sleep(ARXIV_RATE_LIMIT_DELAY)

    return papers[:target]


if __name__ == "__main__":
    papers = collect_rag_papers(target=ARXIV_TOTAL_TARGET)
    print(f"\nCollected {len(papers)} papers.")
    if papers:
        print("Sample paper:")
        for key, value in papers[0].items():
            display = value[:200] if isinstance(value, str) else value
            print(f"  {key}: {display}")
