"""
arXiv adapter.

Uses the public arXiv export API (Atom XML over HTTP, no auth, no rate limit
for normal usage). Parses with BeautifulSoup's built-in html parser so we
avoid an optional `lxml` dependency.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import requests
from bs4 import BeautifulSoup

from discovery.base import DiscoveredPaper

logger = logging.getLogger(__name__)

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\S+?)(?:v\d+)?$")
WHITESPACE_RE = re.compile(r"\s+")


def _arxiv_id_from_atom_id(raw_id: str) -> str:
    match = ARXIV_ID_RE.search(raw_id.strip().rstrip("/"))
    if match:
        return match.group(1)
    return raw_id.rsplit("/", 1)[-1]


def search(query: str, limit: int = 8) -> List[DiscoveredPaper]:
    """Search arXiv for `query` and return up to `limit` papers."""
    response = requests.get(
        ARXIV_API_URL,
        params={
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
        },
        timeout=15,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    results: List[DiscoveredPaper] = []
    for entry in soup.find_all("entry"):
        raw_id = entry.find("id").get_text(strip=True) if entry.find("id") else ""
        arxiv_id = _arxiv_id_from_atom_id(raw_id)
        title = entry.find("title").get_text(" ", strip=True) if entry.find("title") else ""
        abstract = (
            entry.find("summary").get_text(" ", strip=True)
            if entry.find("summary")
            else ""
        )
        authors = [
            author.find("name").get_text(strip=True)
            for author in entry.find_all("author")
            if author.find("name")
        ]
        year: Optional[int] = None
        published = entry.find("published")
        if published:
            try:
                year = int(published.get_text(strip=True)[:4])
            except ValueError:
                pass
        categories = [
            cat.get("term", "")
            for cat in entry.find_all("category")
            if cat.get("term")
        ]

        if not title and not abstract:
            continue

        results.append(
            DiscoveredPaper(
                source="arxiv",
                external_id=arxiv_id,
                title=WHITESPACE_RE.sub(" ", title).strip(),
                authors=authors,
                year=year,
                abstract=WHITESPACE_RE.sub(" ", abstract).strip(),
                url=f"https://arxiv.org/abs/{arxiv_id}",
                categories=categories,
            )
        )
    return results
