"""Shared shape for results returned by every discovery adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class DiscoveredPaper:
    """Uniform metadata for a paper returned by any source adapter."""

    source: str  # "arxiv" | "pubmed" | "semantic_scholar"
    external_id: str  # source-specific id (arxiv_id, PMID, S2 paperId)
    title: str
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    abstract: str = ""
    url: str = ""
    categories: List[str] = field(default_factory=list)
    venue: Optional[str] = None
    citation_count: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)
