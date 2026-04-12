# ResearchAI

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-CPU-005571?logo=meta&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)
![Tailwind](https://img.shields.io/badge/Tailwind-CSS-38BDF8?logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**ResearchAI** is a conversational research assistant. It scrapes academic
publication pages, indexes their content in a FAISS vector store, and lets
users query the corpus through natural language. The answering layer runs
on **Groq** for fast LLM inference. A polished Next.js + Tailwind frontend
provides streaming chat, source citations, and on-demand literature reviews.

> Portfolio project — not intended for production deployment.

---

## Architecture

```text
            ┌────────────────────────────────────┐
            │  Publication pages (faculty, lab,  │
            │  arXiv listings, etc.)             │
            └──────────────────┬─────────────────┘
                               │
                   ┌───────────▼────────────┐
                   │ scraper/scraper.py     │
                   │ BeautifulSoup + Selenium│
                   │ → Paper(title, abstract,│
                   │   authors, year, url)  │
                   └───────────┬────────────┘
                               │
                   ┌───────────▼────────────────┐
                   │ preprocessing/             │
                   │ text_pipeline.py           │
                   │ clean → split → 512/50 tok │
                   │ overlapping chunks         │
                   └───────────┬────────────────┘
                               │
                   ┌───────────▼────────────────┐
                   │ indexer/faiss_index.py     │
                   │ sentence-transformers      │
                   │ all-MiniLM-L6-v2           │
                   │ + FAISS IndexFlatIP        │
                   │ (cosine via L2-norm)       │
                   └──┬─────────────────┬───────┘
                      │                 │
       ┌──────────────▼────┐   ┌────────▼──────────────┐
       │ rag/qa_chain.py   │   │ summarizer/           │
       │ LangChain RAG +   │   │ summarizer.py         │
       │ Groq llama-3.3-70b│   │ ranked extractive +   │
       │ streaming /ask    │   │ Groq narrative rewrite│
       └─────────┬─────────┘   └────────┬──────────────┘
                 │                      │
                 └──────────┬───────────┘
                            │
                ┌───────────▼─────────────┐
                │ app.py · FastAPI        │
                │ /search /ask /summarize │
                │ /ingest /papers /health │
                └───────────┬─────────────┘
                            │ CORS
                ┌───────────▼─────────────┐
                │ frontend/  Next.js 15   │
                │ Tailwind chat UI,       │
                │ streaming answers,      │
                │ source citations,       │
                │ ingest + summary panels │
                └─────────────────────────┘
```

---

## Modules

| Path                                                | Responsibility                                                                                              |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| [discovery/](discovery/)                            | Topic-search adapters — one file per source (arXiv, PubMed, Semantic Scholar). Uniform `DiscoveredPaper` contract + registry-pattern dispatch. |
| [scraper/scraper.py](scraper/scraper.py)            | BeautifulSoup + Selenium pipeline. Extracts `Paper(title, abstract, authors, year, url)` from faculty pages.|
| [preprocessing/text_pipeline.py](preprocessing/text_pipeline.py) | Regex cleaning, sentence splitting, overlapping token-window chunking (512 / 50) using the embedding tokenizer. |
| [indexer/faiss_index.py](indexer/faiss_index.py)    | Embeds chunks with `all-MiniLM-L6-v2`, stores them in `faiss.IndexFlatIP`, returns top-k cosine hits, save/load to disk. |
| [rag/qa_chain.py](rag/qa_chain.py)                  | LangChain retriever adapter + custom academic prompt. Uses the official `groq` SDK with streaming. Degrades to retrieval-only output when `GROQ_API_KEY` is missing. |
| [summarizer/summarizer.py](summarizer/summarizer.py)| Embedding-ranked extractive sentence selection with per-paper diversity cap and Groq-driven literature-review rewrite. |
| [app.py](app.py)                                    | FastAPI server: `/health`, `/sources`, `/discover`, `/papers`, `/ingest`, `/ingest_papers`, `/search`, `/ask` (with SSE streaming), `/summarize`, `/`. |
| [config.py](config.py)                              | Centralized environment-driven settings (Groq key/model, embedding model, CORS, chunk sizes).               |
| [frontend/](frontend/)                              | Next.js 15 + Tailwind chat UI.                                                                              |

---

## Tech stack

- **Python 3.10+** (3.12 recommended — `torch`, `sentence-transformers`, `faiss-cpu` don't all ship 3.14 wheels yet)
- **Scraping** — BeautifulSoup 4, Selenium 4, `requests`
- **NLP & embeddings** — `sentence-transformers` (`all-MiniLM-L6-v2`), HuggingFace `transformers` tokenizers
- **Vector store** — FAISS (CPU)
- **RAG orchestration** — LangChain Core (retriever + prompt template)
- **LLM** — Groq (`llama-3.3-70b-versatile` by default) via the official `groq` Python SDK
- **API layer** — FastAPI + Uvicorn, with CORS and SSE streaming
- **Frontend** — Next.js 15 (App Router) · Tailwind CSS · React 19
- **Config** — `python-dotenv`

---

## Setup

### Backend

```bash
git clone https://github.com/Sravya1802/ResearchAI.git
cd ResearchAI

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# then edit .env and set GROQ_API_KEY (https://console.groq.com/keys)

uvicorn app:app --reload
```

The API listens on `http://127.0.0.1:8000`. Interactive Swagger UI:
`http://127.0.0.1:8000/docs`.

Selenium-driven scraping additionally needs Chrome / Chromium installed
locally — Selenium 4 manages the driver automatically.

### Frontend

```bash
cd frontend
cp .env.example .env.local      # adjust NEXT_PUBLIC_API_BASE if needed
npm install
npm run dev
```

Open `http://localhost:3000`.

### Configuration

Backend env vars (see [.env.example](.env.example)):

| Variable           | Purpose                                          | Default                                          |
| ------------------ | ------------------------------------------------ | ------------------------------------------------ |
| `GROQ_API_KEY`     | Groq credentials.                                | — (graceful fallback to retrieval-only output)   |
| `GROQ_MODEL`       | Groq chat model.                                 | `llama-3.3-70b-versatile`                        |
| `EMBEDDING_MODEL`  | sentence-transformers model id.                  | `sentence-transformers/all-MiniLM-L6-v2`         |
| `INDEX_DIR`        | Where FAISS index + metadata are persisted.      | `data/index`                                     |
| `CHUNK_SIZE`       | Token window for chunking.                       | `512`                                            |
| `CHUNK_OVERLAP`    | Token overlap between consecutive windows.       | `50`                                             |
| `CORS_ORIGINS`     | Comma-separated allowed origins.                 | `http://localhost:3000,http://127.0.0.1:3000`    |

Frontend env vars (see [frontend/.env.example](frontend/.env.example)):

| Variable               | Purpose                | Default                  |
| ---------------------- | ---------------------- | ------------------------ |
| `NEXT_PUBLIC_API_BASE` | Backend API base URL. | `http://127.0.0.1:8000`  |

---

## API endpoints

| Method | Path          | Body                                                | Purpose                                                          |
| ------ | ------------- | --------------------------------------------------- | ---------------------------------------------------------------- |
| GET    | `/`           | —                                                   | Endpoint map.                                                    |
| GET    | `/health`     | —                                                   | Liveness, index size, Groq key + model status.                   |
| GET    | `/sources`    | —                                                   | List discovery sources the backend can search.                   |
| GET    | `/discover`   | `?q=…&source=arxiv\|pubmed\|semantic_scholar&limit=…` | Topic search across a paper source. Returns ranked candidates.   |
| GET    | `/papers`     | —                                                   | List indexed papers with per-paper chunk counts.                 |
| POST   | `/ingest`     | `{"urls": [...], "use_selenium": false}`            | Scrape arbitrary URLs, chunk, embed, append to FAISS, persist.   |
| POST   | `/ingest_papers` | `{"papers": [DiscoverHit, ...]}`                 | Index pre-fetched `/discover` results directly (no re-scrape).   |
| POST   | `/search`     | `{"query": "...", "k": 5}`                          | Semantic search; returns top-k chunks with scores.               |
| POST   | `/ask`        | `{"question": "...", "k": 5, "stream": false}`      | RAG QA. Set `stream: true` for SSE token streaming.              |
| POST   | `/summarize`  | `{"focus": "...", "max_sentences": 12}`             | Literature review across the indexed corpus.                     |

---

## Sample query and response

**Request**

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
        "question": "What methods does this group propose for long-document modeling?",
        "k": 4
      }'
```

**Response** (abridged)

```json
{
  "question": "What methods does this group propose for long-document modeling?",
  "answer": "The group has proposed two main approaches. First, a hierarchical sparse-attention transformer that scales linearly with sequence length (Long Transformers). Second, a retrieval-augmented setup where long documents are chunked and re-injected via FAISS-backed retrieval at inference time (RAG Survey).",
  "model": "llama-3.3-70b-versatile",
  "sources": [
    {
      "title": "Hierarchical Sparse Attention for Long Documents",
      "paper_id": "https://example.edu/pubs/long-attn",
      "chunk_id": 0,
      "score": 0.812,
      "text": "We propose a hierarchical extension of self-attention that scales linearly..."
    },
    {
      "title": "Retrieval Augmented Generation: A Survey",
      "paper_id": "https://example.edu/pubs/rag-survey",
      "chunk_id": 1,
      "score": 0.774,
      "text": "Retrieval augmented generation grounds LLM outputs in external corpora..."
    }
  ]
}
```

---

## Programmatic usage

```python
from scraper.scraper import PublicationScraper
from preprocessing.text_pipeline import TextPipeline
from indexer.faiss_index import FAISSIndex
from rag.qa_chain import QAChain

papers = PublicationScraper().scrape("https://example.edu/~prof/pubs.html")
chunks = TextPipeline().chunk_documents([p.to_dict() for p in papers])

index = FAISSIndex()
index.build(chunks)

qa = QAChain(index, k=5)
answer = qa.ask("What datasets does this group use for evaluation?")
print(answer.answer)
for source in answer.sources:
    print(f"  - {source.title} (score={source.score:.3f})")
```

---

## Roadmap

- PDF ingestion via `pypdf` + OCR fallback
- Hybrid BM25 + dense retrieval
- Per-paper conversation memory
- Auth + multi-user index isolation

---

## License

MIT.
