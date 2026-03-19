"""
RAG QA chain.

Wraps the FAISS index in a LangChain retriever, builds a `RetrievalQA`-style
chain with a custom academic prompt, and uses Groq for fast LLM inference.
If `GROQ_API_KEY` is not set the chain returns retrieved sources so the
system degrades gracefully.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Generator, List, Optional, Tuple

from groq import Groq
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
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
    """Retrieve-then-generate chain backed by Groq."""

    def __init__(
        self,
        index: FAISSIndex,
        model: Optional[str] = None,
        k: int = 5,
        temperature: float = 0.1,
        max_tokens: int = 700,
    ) -> None:
        self.index = index
        self.k = k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.client = self._build_client()

        if self.client is None:
            logger.warning(
                "GROQ_API_KEY not set; /ask will return retrieval-only output."
            )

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

    def stream(self, question: str, k: Optional[int] = None) -> Generator[dict, None, None]:
        """Yield events for a streaming answer: sources first, then tokens."""
        top_k = k or self.k
        sources = self.index.search(question, k=top_k)
        yield {"type": "sources", "sources": [self._source_payload(s) for s in sources]}

        if not sources:
            yield {"type": "answer", "delta": "No indexed content yet."}
            yield {"type": "done", "model": None}
            return

        if self.client is None:
            yield {
                "type": "answer",
                "delta": "GROQ_API_KEY not set — returning retrieval-only output.",
            }
            yield {"type": "done", "model": None}
            return

        prompt = QA_PROMPT.format(
            context=self._format_context(sources), question=question
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
            for chunk in response:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield {"type": "answer", "delta": content}
        except Exception as exc:  # noqa: BLE001
            logger.error("Groq streaming failed: %s", exc)
            yield {"type": "error", "detail": str(exc)}
        finally:
            yield {"type": "done", "model": self.model}

    def as_retriever(self, k: Optional[int] = None) -> FAISSLangchainRetriever:
        """Expose a LangChain retriever for downstream chains."""
        return FAISSLangchainRetriever(index=self.index, k=k or self.k)

    def _generate(self, prompt: str) -> Tuple[str, Optional[str]]:
        if self.client is None:
            return (
                "GROQ_API_KEY not set. The top retrieved passages are returned in `sources`.",
                None,
            )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip(), self.model
        except Exception as exc:  # noqa: BLE001
            logger.error("Groq call failed: %s", exc)
            return f"LLM error: {exc}", self.model

    def _build_client(self) -> Optional[Groq]:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return None
        return Groq(api_key=api_key)

    @staticmethod
    def _format_context(sources: List[SearchResult]) -> str:
        blocks: List[str] = []
        for idx, source in enumerate(sources, start=1):
            title = source.title or source.paper_id or f"Source {idx}"
            blocks.append(f"[{idx}] {title}\n{source.text}")
        return "\n\n".join(blocks)

    @staticmethod
    def _source_payload(source: SearchResult) -> dict:
        return {
            "title": source.title,
            "paper_id": source.paper_id,
            "chunk_id": source.chunk_id,
            "score": source.score,
            "text": source.text,
        }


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
