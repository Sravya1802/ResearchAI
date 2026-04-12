"""
Semantic Scholar adapter.

Hits the public Graph API (`/paper/search`). Returns cross-domain results
with citation counts — a useful relevance signal we expose to the UI.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import requests

from discovery.base import DiscoveredPaper

logger = logging.getLogger(__name__)

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
WHITESPACE_RE = re.compile(r"\s+")


def search(query: str, limit: int = 8) -> List[DiscoveredPaper]:
    """Search Semantic Scholar for `query` and return up to `limit` papers."""
    response = requests.get(
        S2_SEARCH_URL,
        params={
            "query": query,
            "limit": limit,
            "fields": "title,authors,year,abstract,url,venue,citationCount,fieldsOfStudy",
        },
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()

    results: List[DiscoveredPaper] = []
    for item in payload.get("data", []):
        paper_id = item.get("paperId") or ""
        title = (item.get("title") or "").strip()
        abstract = (item.get("abstract") or "").strip()
        if not title and not abstract:
            continue

        authors = [
            (a.get("name") or "").strip()
            for a in (item.get("authors") or [])
            if (a.get("name") or "").strip()
        ]
        year: Optional[int] = item.get("year")
        venue: Optional[str] = (item.get("venue") or "").strip() or None
        citation_count = item.get("citationCount")
        categories = item.get("fieldsOfStudy") or []
        url = item.get("url") or f"https://www.semanticscholar.org/paper/{paper_id}"

        results.append(
            DiscoveredPaper(
                source="semantic_scholar",
                external_id=paper_id,
                title=WHITESPACE_RE.sub(" ", title).strip(),
                authors=authors,
                year=year,
                abstract=WHITESPACE_RE.sub(" ", abstract).strip(),
                url=url,
                categories=categories,
                venue=venue,
                citation_count=citation_count,
            )
        )
    return results
