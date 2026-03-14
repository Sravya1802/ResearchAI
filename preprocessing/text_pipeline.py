"""
Text preprocessing pipeline.

Cleans raw paper text, splits it into sentences, and produces overlapping
token-window chunks suitable for sentence-transformer embedding. Token
counting uses the same tokenizer as the target embedding model so the
512/50 window contract is honored exactly.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
MULTI_WHITESPACE_RE = re.compile(r"\s+")
URL_RE = re.compile(r"https?://\S+")
CITATION_RE = re.compile(r"\[\d+(?:[,\s\-]+\d+)*\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[\.\?\!])\s+(?=[A-Z\(\"])")


@dataclass
class Chunk:
    """A token-window chunk plus its provenance metadata."""

    text: str
    chunk_id: int
    paper_id: Optional[str] = None
    title: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class TextPipeline:
    """Clean, sentence-split, and chunk paper text for embedding."""

    def __init__(
        self,
        tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # ------------------------------------------------------------------
    # Cleaning
    # ------------------------------------------------------------------
    @staticmethod
    def clean(text: str) -> str:
        """Normalize whitespace and strip noise from raw paper text."""
        if not text:
            return ""
        text = CONTROL_CHARS_RE.sub(" ", text)
        text = URL_RE.sub(" ", text)
        text = CITATION_RE.sub(" ", text)
        text = text.replace("­", "")  # soft hyphen
        text = MULTI_WHITESPACE_RE.sub(" ", text)
        return text.strip()

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """Lightweight sentence splitter that avoids heavy NLTK setup."""
        if not text:
            return []
        sentences = SENTENCE_SPLIT_RE.split(text)
        return [s.strip() for s in sentences if s.strip()]

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    def chunk_text(
        self,
        text: str,
        paper_id: Optional[str] = None,
        title: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> List[Chunk]:
        """Produce overlapping token-window chunks from a piece of text."""
        cleaned = self.clean(text)
        if not cleaned:
            return []

        sentences = self.split_sentences(cleaned) or [cleaned]
        encoded = [self.tokenizer.encode(s, add_special_tokens=False) for s in sentences]

        chunks: List[Chunk] = []
        current_ids: List[int] = []
        current_sentences: List[str] = []
        chunk_id = 0
        base_metadata = metadata or {}

        for sentence, ids in zip(sentences, encoded):
            if not ids:
                continue

            if len(ids) > self.chunk_size:
                if current_ids:
                    chunks.append(
                        self._materialize_chunk(
                            current_sentences, chunk_id, paper_id, title, base_metadata
                        )
                    )
                    chunk_id += 1
                    current_ids, current_sentences = self._carry_over(
                        current_ids, current_sentences
                    )
                split_pieces = self._split_long_sentence(
                    ids, chunk_id, paper_id, title, base_metadata
                )
                chunks.extend(split_pieces)
                chunk_id += len(split_pieces)
                continue

            if len(current_ids) + len(ids) > self.chunk_size:
                chunks.append(
                    self._materialize_chunk(
                        current_sentences, chunk_id, paper_id, title, base_metadata
                    )
                )
                chunk_id += 1
                current_ids, current_sentences = self._carry_over(
                    current_ids, current_sentences
                )

            current_ids.extend(ids)
            current_sentences.append(sentence)

        if current_ids:
            chunks.append(
                self._materialize_chunk(
                    current_sentences, chunk_id, paper_id, title, base_metadata
                )
            )

        return chunks

    def chunk_documents(self, documents: Iterable[dict]) -> List[Chunk]:
        """Chunk a stream of dicts shaped like `Paper.to_dict()`."""
        all_chunks: List[Chunk] = []
        for index, doc in enumerate(documents):
            paper_id = str(doc.get("id") or doc.get("url") or index)
            title = doc.get("title")
            body = " ".join(
                str(doc.get(field_name, ""))
                for field_name in ("title", "abstract")
                if doc.get(field_name)
            )
            metadata = {k: v for k, v in doc.items() if k != "abstract"}
            all_chunks.extend(
                self.chunk_text(body, paper_id=paper_id, title=title, metadata=metadata)
            )
        return all_chunks

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _carry_over(
        self, ids: List[int], sentences: List[str]
    ) -> Tuple[List[int], List[str]]:
        """Return the trailing-overlap window for the next chunk."""
        if self.chunk_overlap <= 0 or not sentences:
            return [], []

        kept_ids: List[int] = []
        kept_sentences: List[str] = []
        for sentence in reversed(sentences):
            sentence_ids = self.tokenizer.encode(sentence, add_special_tokens=False)
            if len(kept_ids) + len(sentence_ids) > self.chunk_overlap and kept_ids:
                break
            kept_ids = sentence_ids + kept_ids
            kept_sentences.insert(0, sentence)
        return kept_ids, kept_sentences

    def _materialize_chunk(
        self,
        sentences: List[str],
        chunk_id: int,
        paper_id: Optional[str],
        title: Optional[str],
        metadata: dict,
    ) -> Chunk:
        text = " ".join(sentences).strip()
        return Chunk(
            text=text,
            chunk_id=chunk_id,
            paper_id=paper_id,
            title=title,
            metadata=dict(metadata),
        )

    def _split_long_sentence(
        self,
        ids: List[int],
        chunk_id_start: int,
        paper_id: Optional[str],
        title: Optional[str],
        metadata: dict,
    ) -> List[Chunk]:
        """Slice a sentence that exceeds the window into stride pieces."""
        stride = max(1, self.chunk_size - self.chunk_overlap)
        pieces: List[Chunk] = []
        offset = 0
        for start in range(0, len(ids), stride):
            window = ids[start : start + self.chunk_size]
            if not window:
                break
            decoded = self.tokenizer.decode(window, skip_special_tokens=True)
            pieces.append(
                Chunk(
                    text=decoded.strip(),
                    chunk_id=chunk_id_start + offset,
                    paper_id=paper_id,
                    title=title,
                    metadata=dict(metadata),
                )
            )
            offset += 1
            if start + self.chunk_size >= len(ids):
                break
        return pieces


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample = (
        "Transformers have reshaped NLP. They rely on self-attention. "
        "This paper proposes a hierarchical extension that scales linearly. "
        "We evaluate on long-document benchmarks and report state-of-the-art results."
    )
    pipeline = TextPipeline(chunk_size=32, chunk_overlap=8)
    for chunk in pipeline.chunk_text(sample, paper_id="demo", title="Demo Paper"):
        print(chunk.chunk_id, chunk.text)
