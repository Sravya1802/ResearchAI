# ResearchAI

A conversational research assistant that scrapes academic publication pages,
indexes their content in a FAISS vector store, and lets users query papers
through natural language.

## Status

Early scaffolding. The scraping pipeline lands first; downstream modules
(preprocessing, indexer, RAG, summarizer, FastAPI app) follow in later
commits.

## Modules planned

- `scraper/` — BeautifulSoup + Selenium pipeline for publication pages.
- `preprocessing/` — cleaning, sentence splitting, and overlapping chunking.
- `indexer/` — FAISS vector store backed by `sentence-transformers`.
- `rag/` — LangChain RetrievalQA chain with OpenAI primary + fallback.
- `summarizer/` — chunk-based literature review summaries.
- `app.py` — FastAPI server exposing search, ask, and summarize endpoints.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Scraper quickstart

```bash
python -m scraper.scraper "https://example.edu/~prof/publications.html" \
    --out data/papers.json
```
