"""
FastAPI backend for ResearchAI.

Exposes endpoints for ingesting publication URLs, semantic search over
indexed chunks, RAG question answering (with optional streaming), and
literature-review summarization. CORS is open to the Next.js dev server
by default.

Run with:
    uvicorn app:app --reload
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import settings
from indexer.faiss_index import FAISSIndex
from preprocessing.text_pipeline import Chunk, TextPipeline
from rag.qa_chain import QAChain
from scraper.scraper import PublicationScraper
from summarizer.summarizer import LiteratureSummarizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("researchai")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    urls: List[str] = Field(..., description="Publication listing URLs to scrape")
    use_selenium: bool = Field(False, description="Render JavaScript via Selenium")


class IngestResponse(BaseModel):
    papers_scraped: int
    chunks_indexed: int
    titles: List[str]


class SearchRequest(BaseModel):
    query: str
    k: int = Field(5, ge=1, le=50)


class SearchHit(BaseModel):
    title: Optional[str] = None
    paper_id: Optional[str] = None
    chunk_id: Optional[int] = None
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    results: List[SearchHit]


class AskRequest(BaseModel):
    question: str
    k: int = Field(5, ge=1, le=20)
    stream: bool = Field(False, description="Stream answer tokens via SSE")


class AskResponse(BaseModel):
    question: str
    answer: str
    model: Optional[str] = None
    sources: List[SearchHit]


class SummarizeRequest(BaseModel):
    focus: str = "key findings and methods"
    max_sentences: int = Field(12, ge=3, le=40)
    paper_id: Optional[str] = None


class SummarizeResponse(BaseModel):
    focus: str
    summary: str
    extractive_sentences: List[str]
    covered_papers: List[str]
    model: Optional[str] = None


class PaperRow(BaseModel):
    paper_id: Optional[str] = None
    title: Optional[str] = None
    url: Optional[str] = None
    year: Optional[int] = None
    chunk_count: int


# ---------------------------------------------------------------------------
# App + shared state
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ResearchAI",
    version="0.1.0",
    description="Conversational research assistant over scraped academic papers.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class State:
    """Container for lazily-initialized components."""

    def __init__(self) -> None:
        self.scraper = PublicationScraper()
        self.pipeline = TextPipeline(
            tokenizer_name=settings.embedding_model,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.index = FAISSIndex(model_name=settings.embedding_model)
        self.summarizer = LiteratureSummarizer(embedding_model=settings.embedding_model)
        self._qa: Optional[QAChain] = None
        self._load_index_if_present()

    def _load_index_if_present(self) -> None:
        marker = settings.index_dir / FAISSIndex.INDEX_FILE
        if marker.exists():
            try:
                self.index.load(settings.index_dir)
                logger.info("Loaded existing FAISS index from %s", settings.index_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load index: %s", exc)

    def qa_chain(self) -> QAChain:
        if self._qa is None:
            self._qa = QAChain(index=self.index)
        return self._qa


state = State()


def _hit(result) -> SearchHit:
    return SearchHit(
        title=result.title,
        paper_id=result.paper_id,
        chunk_id=result.chunk_id,
        score=result.score,
        text=result.text,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> dict:
    """Landing route — lists available endpoints."""
    return {
        "name": "ResearchAI",
        "version": app.version,
        "docs": "/docs",
        "endpoints": {
            "GET  /health": "Liveness + index size + which LLM keys are configured.",
            "GET  /papers": "List indexed papers with their chunk counts.",
            "POST /ingest": "Scrape URLs, chunk, embed, append to FAISS, persist.",
            "POST /search": "Semantic search over indexed chunks.",
            "POST /ask": "RAG QA — answer + cited source chunks. Supports stream=true.",
            "POST /summarize": "Literature review across the indexed corpus.",
        },
    }


@app.get("/health")
def health() -> dict:
    """Liveness probe + index size + key status."""
    total = state.index.index.ntotal if state.index.index is not None else 0
    return {
        "status": "ok",
        "indexed_chunks": total,
        "papers": len({m.get("paper_id") for m in state.index.metadata}) if state.index.metadata else 0,
        "has_groq": settings.has_groq,
        "model": settings.groq_model,
    }


@app.get("/papers", response_model=List[PaperRow])
def papers() -> List[PaperRow]:
    """List indexed papers with their per-paper chunk counts."""
    by_paper: dict[str, PaperRow] = {}
    for meta in state.index.metadata:
        paper_id = meta.get("paper_id") or "unknown"
        if paper_id not in by_paper:
            inner = meta.get("metadata", {}) or {}
            by_paper[paper_id] = PaperRow(
                paper_id=paper_id,
                title=meta.get("title"),
                url=inner.get("url"),
                year=inner.get("year"),
                chunk_count=0,
            )
        by_paper[paper_id].chunk_count += 1
    return list(by_paper.values())


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    """Scrape URLs, chunk text, and append to the FAISS index."""
    papers = state.scraper.scrape_many(req.urls, use_selenium=req.use_selenium)
    if not papers:
        raise HTTPException(status_code=422, detail="No papers extracted from URLs.")

    docs = [p.to_dict() for p in papers]
    chunks: List[Chunk] = state.pipeline.chunk_documents(docs)
    if not chunks:
        raise HTTPException(status_code=422, detail="Papers produced no chunkable text.")

    state.index.add(chunks)
    state.index.save(settings.index_dir)

    return IngestResponse(
        papers_scraped=len(papers),
        chunks_indexed=len(chunks),
        titles=[p.title for p in papers],
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """Run semantic search over the indexed chunks."""
    results = state.index.search(req.query, k=req.k)
    return SearchResponse(query=req.query, results=[_hit(r) for r in results])


@app.post("/ask")
def ask(req: AskRequest):
    """Answer a natural-language question with RAG over the indexed chunks."""
    if req.stream:
        def event_stream():
            for event in state.qa_chain().stream(req.question, k=req.k):
                yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    answer = state.qa_chain().ask(req.question, k=req.k)
    return AskResponse(
        question=answer.question,
        answer=answer.answer,
        model=answer.model,
        sources=[_hit(s) for s in answer.sources],
    )


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    """Produce a literature review for indexed content matching the focus."""
    metadata = state.index.metadata
    if not metadata:
        raise HTTPException(status_code=404, detail="Index is empty; ingest papers first.")

    selected = [
        Chunk(
            text=m["text"],
            chunk_id=m.get("chunk_id", 0),
            paper_id=m.get("paper_id"),
            title=m.get("title"),
            metadata=m.get("metadata", {}),
        )
        for m in metadata
        if req.paper_id is None or m.get("paper_id") == req.paper_id
    ]
    if not selected:
        raise HTTPException(status_code=404, detail="No chunks matched the supplied paper_id.")

    result = state.summarizer.summarize(
        selected, focus=req.focus, max_sentences=req.max_sentences
    )
    return SummarizeResponse(**result.to_dict())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
