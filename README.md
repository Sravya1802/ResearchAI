# ResearchAI

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-CPU-005571?logo=meta&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1c3c3c)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**ResearchAI** is a conversational research assistant. It scrapes academic
publication pages, indexes their content in a FAISS vector store, and lets
users query the corpus through natural language. A LangChain RetrievalQA
chain answers questions over the indexed papers, with an OpenAI primary
model and a Perplexity fallback. A separate summarizer module produces
focused literature reviews on demand.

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
                       │  scraper/scraper.py    │
                       │  BeautifulSoup +       │
                       │  Selenium fallback     │
                       │  → Paper(title,        │
                       │     abstract, authors, │
                       │     year)              │
                       └───────────┬────────────┘
                                   │
                       ┌───────────▼─────────────────┐
                       │  preprocessing/             │
                       │  text_pipeline.py           │
                       │  clean → split → 512/50 tok │
                       │  overlapping chunks         │
                       └───────────┬─────────────────┘
                                   │
                       ┌───────────▼─────────────────┐
                       │  indexer/faiss_index.py     │
                       │  sentence-transformers      │
                       │  all-MiniLM-L6-v2           │
                       │  + FAISS IndexFlatIP        │
                       │  (cosine via L2-norm)       │
                       └───┬──────────────┬──────────┘
                           │              │
              ┌────────────▼───┐    ┌─────▼───────────────┐
              │ rag/           │    │ summarizer/         │
              │ qa_chain.py    │    │ summarizer.py       │
              │ LangChain RAG  │    │ embedding-ranked    │
              │ OpenAI primary │    │ extractive + LLM    │
              │ Perplexity FB  │    │ literature review   │
              └───────┬────────┘    └─────────┬───────────┘
                      │                       │
                      └───────────┬───────────┘
                                  │
                       ┌──────────▼──────────┐
                       │  app.py — FastAPI   │
                       │  /search /ask       │
                       │  /summarize /ingest │
                       └─────────────────────┘
```

---

## Modules

| Path                              | Responsibility                                                            |
| --------------------------------- | ------------------------------------------------------------------------- |
| [scraper/scraper.py](scraper/scraper.py)               | BeautifulSoup + Selenium pipeline. Extracts `Paper(title, abstract, authors, year, url)` from faculty pages. |
| [preprocessing/text_pipeline.py](preprocessing/text_pipeline.py) | Regex cleaning, sentence splitting, and overlapping token-window chunking (512 tokens / 50 overlap) using the embedding model's own tokenizer. |
| [indexer/faiss_index.py](indexer/faiss_index.py)       | Embeds chunks with `all-MiniLM-L6-v2`, stores them in `faiss.IndexFlatIP`, and returns top-k cosine-similarity hits with scores. Save / load to disk. |
| [rag/qa_chain.py](rag/qa_chain.py)                     | LangChain retriever adapter + custom academic prompt. Orchestrates OpenAI primary with Perplexity fallback; degrades to retrieval-only output when no keys are configured. |
| [summarizer/summarizer.py](summarizer/summarizer.py)   | Embedding-ranked extractive sentence selection with per-paper diversity cap and optional LLM rewrite into a narrative literature review. |
| [app.py](app.py)                                       | FastAPI server with `/health`, `/ingest`, `/search`, `/ask`, `/summarize`.|
| [config.py](config.py)                                 | Centralized environment-driven settings.                                  |

---

## Tech stack

- **Python 3.10+**
- **Scraping** — BeautifulSoup 4, Selenium 4, `requests`
- **NLP & embeddings** — `sentence-transformers` (`all-MiniLM-L6-v2`), HuggingFace `transformers` tokenizers
- **Vector store** — FAISS (CPU)
- **RAG orchestration** — LangChain, `langchain-openai`
- **LLMs** — OpenAI Chat Completions (primary), Perplexity (fallback)
- **API layer** — FastAPI + Uvicorn
- **Config** — `python-dotenv`

---

## Setup

```bash
git clone https://github.com/Sravya1802/ResearchAI.git
cd ResearchAI

# Python 3.10–3.12 recommended (some deps lack 3.14 wheels at time of writing).
python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# then fill in OPENAI_API_KEY (and PERPLEXITY_API_KEY if you want a fallback)
```

Selenium-driven scraping additionally needs Chrome / Chromium installed
locally — Selenium 4 manages the driver automatically.

### Configuration

All runtime configuration is environment-driven. See [.env.example](.env.example).

| Variable             | Purpose                                          | Default                                          |
| -------------------- | ------------------------------------------------ | ------------------------------------------------ |
| `OPENAI_API_KEY`     | Primary LLM credentials.                         | —                                                |
| `OPENAI_MODEL`       | OpenAI chat model.                               | `gpt-4o-mini`                                    |
| `PERPLEXITY_API_KEY` | Optional fallback LLM credentials.               | —                                                |
| `PERPLEXITY_MODEL`   | Perplexity model name.                           | `llama-3.1-sonar-large-128k-online`              |
| `EMBEDDING_MODEL`    | sentence-transformers model id.                  | `sentence-transformers/all-MiniLM-L6-v2`         |
| `INDEX_DIR`          | Where FAISS index + metadata are persisted.      | `data/index`                                     |
| `CHUNK_SIZE`         | Token window for chunking.                       | `512`                                            |
| `CHUNK_OVERLAP`      | Token overlap between consecutive windows.       | `50`                                             |

---

## Running the API

```bash
uvicorn app:app --reload
```

Server listens on `http://127.0.0.1:8000`. Interactive Swagger docs at
`http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Path          | Body                                                | Purpose                                              |
| ------ | ------------- | --------------------------------------------------- | ---------------------------------------------------- |
| GET    | `/health`     | —                                                   | Liveness probe + index size + which keys are set.    |
| POST   | `/ingest`     | `{"urls": [...], "use_selenium": false}`            | Scrape, chunk, embed, append to FAISS, persist.      |
| POST   | `/search`     | `{"query": "...", "k": 5}`                          | Semantic search; returns top-k chunks with scores.   |
| POST   | `/ask`        | `{"question": "...", "k": 5}`                       | RAG QA — answer + cited source chunks.               |
| POST   | `/summarize`  | `{"focus": "...", "max_sentences": 12}`             | Literature review across the indexed corpus.         |

---

## Sample query and response

**Request**

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
        "question": "What methods has this group proposed for long-document modeling?",
        "k": 4
      }'
```

**Response** (abridged)

```json
{
  "question": "What methods has this group proposed for long-document modeling?",
  "answer": "The group has proposed two main approaches. First, a hierarchical sparse-attention transformer that scales linearly with sequence length (Long Transformers). Second, a retrieval-augmented setup where long documents are chunked and re-injected via FAISS-backed retrieval at inference time (RAG Survey). Both are evaluated on long-document benchmarks; the hierarchical model wins on perplexity while the retrieval setup dominates on factual QA.",
  "model": "gpt-4o-mini",
  "sources": [
    {
      "title": "Long Transformers",
      "paper_id": "https://example.edu/pubs/long-transformers",
      "chunk_id": 0,
      "score": 0.812,
      "text": "We propose a hierarchical extension of self-attention that scales linearly..."
    },
    {
      "title": "RAG Survey",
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
- Streaming responses on `/ask`

---

## License

MIT.
