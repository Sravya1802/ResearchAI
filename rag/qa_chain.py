"""
RAG QA chain.

Wraps the FAISS index in a LangChain retriever, builds a `RetrievalQA`-style
chain with a custom academic prompt, and orchestrates an OpenAI primary
model with a Perplexity fallback. If no LLM credentials are configured the
chain still returns retrieved sources so the system degrades gracefully.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

from langchain.prompts import PromptTemplate
from langchain.schema import BaseRetriever, Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_openai import ChatOpenAI
from pydantic import Field

from indexer.faiss_index import FAISSIndex, SearchResult

logger = logging.getLogger(__name__)


QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a research assistant answering questions about academic papers.\n"
        "Use ONLY the context below. If the context is insufficient, say so.\n"
        "Cite the paper titles you draw from in parentheses.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    ),
)


@dataclass
class QAResponse:
    """Container for a generated answer plus its source chunks."""

    question: str
    answer: str
    sources: List[SearchResult] = field(default_factory=list)
    model: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "model": self.model,
            "sources": [
                {
                    "title": s.title,
                    "paper_id": s.paper_id,
                    "chunk_id": s.chunk_id,
                    "score": s.score,
                    "text": s.text,
                }
                for s in self.sources
            ],
        }


class FAISSLangchainRetriever(BaseRetriever):
    """LangChain `BaseRetriever` adapter around `FAISSIndex`."""

    index: FAISSIndex = Field(...)
    k: int = Field(default=5)
    last_results: List[SearchResult] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        results = self.index.search(query, k=self.k)
        self.last_results = results
        return [
            Document(
                page_content=r.text,
                metadata={
                    "title": r.title,
                    "paper_id": r.paper_id,
                    "chunk_id": r.chunk_id,
                    "score": r.score,
                },
            )
            for r in results
        ]


class QAChain:
    """Retrieve-then-generate chain with OpenAI primary + Perplexity fallback."""

    def __init__(
        self,
        index: FAISSIndex,
        openai_model: Optional[str] = None,
        perplexity_model: Optional[str] = None,
        k: int = 5,
        temperature: float = 0.1,
    ) -> None:
        self.index = index
        self.k = k
        self.temperature = temperature
        self.openai_model = openai_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.perplexity_model = perplexity_model or os.getenv(
            "PERPLEXITY_MODEL", "llama-3.1-sonar-large-128k-online"
        )

        self.primary_llm = self._build_openai_llm()
        self.fallback_llm = self._build_perplexity_llm()

        if self.primary_llm is None and self.fallback_llm is None:
            logger.warning(
                "No LLM credentials configured; QA will return retrieval-only output."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ask(self, question: str, k: Optional[int] = None) -> QAResponse:
        """Run retrieval + generation for the question."""
        top_k = k or self.k
        sources = self.index.search(question, k=top_k)
        if not sources:
            return QAResponse(question=question, answer="No indexed content yet.", sources=[])

        context = self._format_context(sources)
        prompt = QA_PROMPT.format(context=context, question=question)

        answer_text, model_name = self._generate(prompt)
        return QAResponse(
            question=question, answer=answer_text, sources=sources, model=model_name
        )

    def as_retriever(self, k: Optional[int] = None) -> FAISSLangchainRetriever:
        """Expose a LangChain retriever for downstream chains."""
        return FAISSLangchainRetriever(index=self.index, k=k or self.k)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _generate(self, prompt: str) -> tuple[str, Optional[str]]:
        if self.primary_llm is not None:
            try:
                return self._invoke(self.primary_llm, prompt), self.openai_model
            except Exception as exc:  # noqa: BLE001
                logger.warning("Primary LLM failed (%s); falling back.", exc)

        if self.fallback_llm is not None:
            try:
                return self._invoke(self.fallback_llm, prompt), self.perplexity_model
            except Exception as exc:  # noqa: BLE001
                logger.error("Fallback LLM also failed: %s", exc)

        return (
            "LLM unavailable. The top retrieved passages are returned in `sources`.",
            None,
        )

    @staticmethod
    def _invoke(llm: Any, prompt: str) -> str:
        response = llm.invoke(prompt)
        if hasattr(response, "content"):
            return response.content.strip()
        return str(response).strip()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _build_openai_llm(self) -> Optional[ChatOpenAI]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        return ChatOpenAI(
            model=self.openai_model,
            temperature=self.temperature,
            api_key=api_key,
        )

    def _build_perplexity_llm(self) -> Optional[ChatOpenAI]:
        api_key = os.getenv("PERPLEXITY_API_KEY")
        if not api_key:
            return None
        return ChatOpenAI(
            model=self.perplexity_model,
            temperature=self.temperature,
            api_key=api_key,
            base_url="https://api.perplexity.ai",
        )

    @staticmethod
    def _format_context(sources: List[SearchResult]) -> str:
        blocks: List[str] = []
        for idx, source in enumerate(sources, start=1):
            title = source.title or source.paper_id or f"Source {idx}"
            blocks.append(f"[{idx}] {title}\n{source.text}")
        return "\n\n".join(blocks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from preprocessing.text_pipeline import Chunk

    chunks = [
        Chunk(text="RAG retrieves documents then conditions an LLM on them.", chunk_id=0, title="RAG"),
        Chunk(text="FAISS performs efficient inner-product search on dense vectors.", chunk_id=1, title="FAISS"),
    ]
    index = FAISSIndex()
    index.build(chunks)
    chain = QAChain(index, k=2)
    print(chain.ask("How does retrieval augmented generation work?").to_dict())
