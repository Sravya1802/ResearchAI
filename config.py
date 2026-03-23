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
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for ResearchAI."""

    groq_api_key: Optional[str]
    groq_model: str

    embedding_model: str
    index_dir: Path

    chunk_size: int
    chunk_overlap: int

    cors_origins: List[str]

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_list(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


def load_settings() -> Settings:
    """Read settings from the environment and return an immutable view."""
    index_dir_value = os.getenv("INDEX_DIR")
    index_dir = Path(index_dir_value) if index_dir_value else PROJECT_ROOT / "data" / "index"
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        index_dir=index_dir,
        chunk_size=_get_int("CHUNK_SIZE", 512),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 50),
        cors_origins=_get_list(
            "CORS_ORIGINS",
            ["http://localhost:3000", "http://127.0.0.1:3000"],
        ),
    )


settings = load_settings()


if __name__ == "__main__":
    s = load_settings()
    print(f"   has_groq    = {s.has_groq}")
    print(f"   groq_model  = {s.groq_model}")
    print(f"   embedding   = {s.embedding_model}")
    print(f"   index_dir   = {s.index_dir}")
    print(f"   chunk_size  = {s.chunk_size}")
    print(f"   chunk_olap  = {s.chunk_overlap}")
    print(f"   cors_origins = {s.cors_origins}")
