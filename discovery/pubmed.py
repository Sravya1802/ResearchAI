"""
PubMed adapter.

Uses NCBI's E-utilities: `esearch` to resolve a query to PMIDs, then `efetch`
to pull title, abstract, authors, journal, year for each. No auth required;
NCBI requests a tool/email contact header for high-volume use.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import requests
from bs4 import BeautifulSoup

from discovery.base import DiscoveredPaper

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
WHITESPACE_RE = re.compile(r"\s+")


def _esearch(query: str, limit: int) -> List[str]:
    response = requests.get(
        ESEARCH_URL,
        params={
            "db": "pubmed",
            "term": query,
            "retmax": limit,
            "retmode": "json",
            "sort": "relevance",
        },
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("esearchresult", {}).get("idlist", [])


def _efetch(pmids: List[str]) -> str:
    response = requests.get(
        EFETCH_URL,
        params={
            "db": "pubmed",
            "id": ",".join(pmids),
            "rettype": "abstract",
            "retmode": "xml",
        },
        timeout=20,
    )
    response.raise_for_status()
    return response.text


def _parse_article(article) -> Optional[DiscoveredPaper]:
    pmid_el = article.find("pmid")
    if not pmid_el:
        return None
    pmid = pmid_el.get_text(strip=True)

    title_el = article.find("articletitle")
    title = title_el.get_text(" ", strip=True) if title_el else ""

    abstract_parts: List[str] = []
    for abs_text in article.find_all("abstracttext"):
        label = abs_text.get("label")
        text = abs_text.get_text(" ", strip=True)
        abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = " ".join(abstract_parts)

    authors: List[str] = []
    for author in article.find_all("author"):
        last = author.find("lastname")
        first = author.find("forename") or author.find("initials")
        if last:
            name = last.get_text(strip=True)
            if first:
                name = f"{first.get_text(strip=True)} {name}"
            authors.append(name)

    year: Optional[int] = None
    pubdate = article.find("pubdate")
    if pubdate and pubdate.find("year"):
        try:
            year = int(pubdate.find("year").get_text(strip=True))
        except ValueError:
            year = None

    venue_el = article.find("journal")
    venue = None
    if venue_el and venue_el.find("title"):
        venue = venue_el.find("title").get_text(" ", strip=True)

    if not title and not abstract:
        return None

    return DiscoveredPaper(
        source="pubmed",
        external_id=pmid,
        title=WHITESPACE_RE.sub(" ", title).strip(),
        authors=authors,
        year=year,
        abstract=WHITESPACE_RE.sub(" ", abstract).strip(),
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        venue=venue,
    )


def search(query: str, limit: int = 8) -> List[DiscoveredPaper]:
    """Search PubMed for `query` and return up to `limit` papers."""
    pmids = _esearch(query, limit)
    if not pmids:
        return []

    xml = _efetch(pmids)
    soup = BeautifulSoup(xml, "html.parser")

    results: List[DiscoveredPaper] = []
    for article in soup.find_all("pubmedarticle"):
        paper = _parse_article(article)
        if paper:
            results.append(paper)
    return results
