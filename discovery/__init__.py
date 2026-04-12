"""
Paper discovery adapters.

Each adapter exposes a uniform `search(query, limit) -> list[DiscoveredPaper]`
function. New sources (CrossRef, OpenAlex, bioRxiv, ...) drop in as another
module without touching the rest of the system.
"""

from discovery.base import DiscoveredPaper
from discovery.arxiv import search as search_arxiv
from discovery.pubmed import search as search_pubmed
from discovery.semantic_scholar import search as search_semantic_scholar

SOURCE_REGISTRY = {
    "arxiv": search_arxiv,
    "pubmed": search_pubmed,
    "semantic_scholar": search_semantic_scholar,
}


def search(source: str, query: str, limit: int = 8):
    """Dispatch a query to the correct source adapter."""
    if source not in SOURCE_REGISTRY:
        raise ValueError(f"Unknown source: {source}. Known: {list(SOURCE_REGISTRY)}")
    return SOURCE_REGISTRY[source](query, limit)


__all__ = [
    "DiscoveredPaper",
    "SOURCE_REGISTRY",
    "search",
    "search_arxiv",
    "search_pubmed",
    "search_semantic_scholar",
]
