"""
FAISS vector store for semantic search over paper chunks.

Embeddings are produced by a HuggingFace sentence-transformer (default
`all-MiniLM-L6-v2`). Vectors are L2-normalized so an inner-product FAISS
index behaves as cosine similarity; returned scores live in [-1, 1].
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from preprocessing.text_pipeline import Chunk

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single hit returned by the indexer."""

    text: str
    score: float
    paper_id: Optional[str] = None
    title: Optional[str] = None
    chunk_id: Optional[int] = None
    metadata: dict = field(default_factory=dict)


class FAISSIndex:
    """Embed chunks with a sentence-transformer and store them in FAISS."""

    INDEX_FILE = "index.faiss"
    META_FILE = "metadata.pkl"
    CONFIG_FILE = "config.json"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index: Optional[faiss.Index] = None
        self.metadata: List[dict] = []

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def build(self, chunks: Sequence[Chunk], batch_size: int = 32) -> None:
        """Build a fresh in-memory index from chunks."""
        if not chunks:
            raise ValueError("No chunks supplied to build()")
        embeddings = self._embed([c.text for c in chunks], batch_size=batch_size)

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)
        self.metadata = [self._chunk_to_meta(c) for c in chunks]
        logger.info("Built FAISS index with %d vectors (dim=%d)", len(chunks), self.dim)

    def add(self, chunks: Sequence[Chunk], batch_size: int = 32) -> None:
        """Append more chunks to an already-built index."""
        if self.index is None:
            self.build(chunks, batch_size=batch_size)
            return
        if not chunks:
            return
        embeddings = self._embed([c.text for c in chunks], batch_size=batch_size)
        self.index.add(embeddings)
        self.metadata.extend(self._chunk_to_meta(c) for c in chunks)

    # ------------------------------------------------------------------
    # Searching
    # ------------------------------------------------------------------
    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        """Return the top-k chunks ranked by cosine similarity."""
        if self.index is None or self.index.ntotal == 0:
            return []
        query_vec = self._embed([query], batch_size=1)
        k = max(1, min(k, self.index.ntotal))
        scores, indices = self.index.search(query_vec, k)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append(
                SearchResult(
                    text=meta["text"],
                    score=float(score),
                    paper_id=meta.get("paper_id"),
                    title=meta.get("title"),
                    chunk_id=meta.get("chunk_id"),
                    metadata=meta.get("metadata", {}),
                )
            )
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Persist the index, metadata, and config to a directory."""
        if self.index is None:
            raise RuntimeError("Cannot save an empty index; call build() first.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(out_dir / self.INDEX_FILE))
        with (out_dir / self.META_FILE).open("wb") as fh:
            pickle.dump(self.metadata, fh)
        with (out_dir / self.CONFIG_FILE).open("w", encoding="utf-8") as fh:
            json.dump({"model_name": self.model_name, "dim": self.dim}, fh, indent=2)
        return out_dir

    def load(self, directory: str | Path) -> None:
        """Load a previously saved index in place."""
        in_dir = Path(directory)
        config_path = in_dir / self.CONFIG_FILE
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("model_name") and config["model_name"] != self.model_name:
                logger.warning(
                    "Loading index built with %s into a %s indexer",
                    config["model_name"],
                    self.model_name,
                )

        self.index = faiss.read_index(str(in_dir / self.INDEX_FILE))
        with (in_dir / self.META_FILE).open("rb") as fh:
            self.metadata = pickle.load(fh)
        logger.info(
            "Loaded FAISS index with %d vectors from %s", self.index.ntotal, in_dir
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _embed(self, texts: Iterable[str], batch_size: int) -> np.ndarray:
        embeddings = self.model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32, copy=False)

    @staticmethod
    def _chunk_to_meta(chunk: Chunk) -> dict:
        return {
            "text": chunk.text,
            "chunk_id": chunk.chunk_id,
            "paper_id": chunk.paper_id,
            "title": chunk.title,
            "metadata": chunk.metadata,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo = [
        Chunk(text="Attention aligns query and key vectors.", chunk_id=0, title="A"),
        Chunk(text="RAG combines retrieval with LLM generation.", chunk_id=1, title="B"),
        Chunk(text="FAISS performs efficient similarity search.", chunk_id=2, title="C"),
    ]
    idx = FAISSIndex()
    idx.build(demo)
    for hit in idx.search("How does RAG work?", k=2):
        print(f"{hit.score:.3f}  {hit.title} :: {hit.text}")
