"""
Literature review summarizer.

Uses sentence-transformer embeddings to rank sentences against the query
focus, then assembles a concise extractive summary across all supplied
chunks. When an LLM is configured the extract is further compressed into a
short narrative literature review.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer

from preprocessing.text_pipeline import Chunk, TextPipeline

logger = logging.getLogger(__name__)


SUMMARY_PROMPT = PromptTemplate(
    input_variables=["focus", "extracts"],
    template=(
        "Write a concise literature review on the focus topic below.\n"
        "Use only the supplied extracts. Group related findings, note "
        "agreements and disagreements, and cite paper titles inline.\n\n"
        "Focus: {focus}\n\n"
        "Extracts:\n{extracts}\n\n"
        "Literature Review:"
    ),
)


@dataclass
class SummaryResult:
    """Output of a summarization run."""

    focus: str
    summary: str
    extractive_sentences: List[str] = field(default_factory=list)
    covered_papers: List[str] = field(default_factory=list)
    model: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "focus": self.focus,
            "summary": self.summary,
            "extractive_sentences": self.extractive_sentences,
            "covered_papers": self.covered_papers,
            "model": self.model,
        }


class LiteratureSummarizer:
    """Extractive + optional abstractive summarizer for paper chunks."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        openai_model: Optional[str] = None,
        temperature: float = 0.2,
        max_sentences: int = 12,
    ) -> None:
        self.embedder = SentenceTransformer(embedding_model)
        self.pipeline = TextPipeline(tokenizer_name=embedding_model)
        self.max_sentences = max_sentences
        self.openai_model = openai_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.llm = self._build_llm()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def summarize(
        self,
        chunks: Sequence[Chunk],
        focus: str = "key findings and methods",
        max_sentences: Optional[int] = None,
    ) -> SummaryResult:
        """Produce a literature review across the supplied chunks."""
        if not chunks:
            return SummaryResult(focus=focus, summary="No content supplied.")

        sentences, attribution = self._collect_sentences(chunks)
        if not sentences:
            return SummaryResult(focus=focus, summary="No usable sentences found.")

        top_sentences = self._rank(sentences, attribution, focus, max_sentences)
        covered = sorted({title for _, title in top_sentences if title})

        extractive_text = self._format_extracts(top_sentences)
        narrative, model_name = self._compress(focus, extractive_text)

        return SummaryResult(
            focus=focus,
            summary=narrative or extractive_text,
            extractive_sentences=[s for s, _ in top_sentences],
            covered_papers=covered,
            model=model_name,
        )

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------
    def _collect_sentences(
        self, chunks: Sequence[Chunk]
    ) -> Tuple[List[str], List[Optional[str]]]:
        sentences: List[str] = []
        attribution: List[Optional[str]] = []
        for chunk in chunks:
            for sentence in self.pipeline.split_sentences(chunk.text):
                if 30 <= len(sentence) <= 600:
                    sentences.append(sentence)
                    attribution.append(chunk.title or chunk.paper_id)
        return sentences, attribution

    def _rank(
        self,
        sentences: List[str],
        attribution: List[Optional[str]],
        focus: str,
        max_sentences: Optional[int],
    ) -> List[Tuple[str, Optional[str]]]:
        sentence_embeddings = self.embedder.encode(
            sentences, normalize_embeddings=True, show_progress_bar=False
        )
        focus_embedding = self.embedder.encode(
            [focus], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = sentence_embeddings @ focus_embedding

        limit = max_sentences or self.max_sentences
        order = np.argsort(-scores)[: limit * 3]

        selected: List[Tuple[str, Optional[str]]] = []
        seen_per_paper: dict[Optional[str], int] = {}
        for idx in order:
            title = attribution[idx]
            if seen_per_paper.get(title, 0) >= 3:
                continue
            seen_per_paper[title] = seen_per_paper.get(title, 0) + 1
            selected.append((sentences[idx], title))
            if len(selected) >= limit:
                break
        return selected

    def _compress(
        self, focus: str, extracts: str
    ) -> Tuple[Optional[str], Optional[str]]:
        if self.llm is None:
            return None, None
        prompt = SUMMARY_PROMPT.format(focus=focus, extracts=extracts)
        try:
            response = self.llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            return content.strip(), self.openai_model
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM compression failed (%s); returning extractive summary.", exc)
            return None, None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _format_extracts(top_sentences: Sequence[Tuple[str, Optional[str]]]) -> str:
        lines: List[str] = []
        for sentence, title in top_sentences:
            tag = f" ({title})" if title else ""
            lines.append(f"- {sentence}{tag}")
        return "\n".join(lines)

    def _build_llm(self) -> Optional[ChatOpenAI]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        return ChatOpenAI(
            model=self.openai_model,
            temperature=self.temperature,
            api_key=api_key,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo_chunks = [
        Chunk(
            text=(
                "Transformer architectures dominate modern NLP. "
                "They rely on self-attention to model long-range dependencies. "
                "Recent work scales them to millions of tokens via sparse attention."
            ),
            chunk_id=0,
            title="Long Transformers",
        ),
        Chunk(
            text=(
                "Retrieval augmented generation grounds LLM outputs in external corpora. "
                "It mitigates hallucination by injecting retrieved passages. "
                "FAISS is a common vector backend for such retrieval."
            ),
            chunk_id=1,
            title="RAG Survey",
        ),
    ]
    summarizer = LiteratureSummarizer(max_sentences=4)
    print(summarizer.summarize(demo_chunks, focus="how retrieval improves LLMs").to_dict())
