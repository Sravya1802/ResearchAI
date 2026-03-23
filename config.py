"""
Centralized configuration loader.

Reads settings from environment variables (and any local `.env` file via
python-dotenv). All values are optional — modules degrade gracefully when
credentials are missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for ResearchAI."""

    openai_api_key: Optional[str]
    openai_model: str

    perplexity_api_key: Optional[str]
    perplexity_model: str

    embedding_model: str
    index_dir: Path

    chunk_size: int
    chunk_overlap: int

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def has_perplexity(self) -> bool:
        return bool(self.perplexity_api_key)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def load_settings() -> Settings:
    """Read settings from the environment and return an immutable view."""
    index_dir = Path(os.getenv("INDEX_DIR", PROJECT_ROOT / "data" / "index"))
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        perplexity_api_key=os.getenv("PERPLEXITY_API_KEY") or None,
        perplexity_model=os.getenv(
            "PERPLEXITY_MODEL", "llama-3.1-sonar-large-128k-online"
        ),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        index_dir=index_dir,
        chunk_size=_get_int("CHUNK_SIZE", 512),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 50),
    )


settings = load_settings()


if __name__ == "__main__":
    s = load_settings()
    redacted = {
        **s.__dict__,
        "openai_api_key": "set" if s.openai_api_key else "missing",
        "perplexity_api_key": "set" if s.perplexity_api_key else "missing",
        "index_dir": str(s.index_dir),
    }
    for key, value in redacted.items():
        print(f"{key:>20} = {value}")
