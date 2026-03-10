# ResearchAI

A conversational research assistant that scrapes academic publication pages,
indexes their content in a FAISS vector store, and lets users query papers
through natural language. Powered by Groq for fast LLM inference.

## Status

Early scaffolding. The scraping pipeline lands first; downstream modules
(preprocessing, indexer, RAG, summarizer, FastAPI app, Next.js frontend)
follow in later commits.

## Modules planned

- `scraper/` — BeautifulSoup + Selenium pipeline for publication pages.
- `preprocessing/` — cleaning, sentence splitting, overlapping chunking.
- `indexer/` — FAISS vector store backed by `sentence-transformers`.
- `rag/` — LangChain RetrievalQA chain with Groq.
- `summarizer/` — chunk-based literature review summaries.
- `app.py` — FastAPI server exposing search, ask, and summarize endpoints.
- `frontend/` — Next.js + Tailwind chat UI.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# fill in GROQ_API_KEY
```

## Scraper quickstart

```bash
python -m scraper.scraper "https://example.edu/~prof/publications.html" \
    --out data/papers.json
```
