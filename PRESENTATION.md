# ResearchAI · Interview Walkthrough

A 15–20 minute presentation script + Q&A prep for the 1-on-1 with a data
scientist. Read this once, do one full dry-run with the demo, then go in.

> Stay in the language the interviewer signals. If they say "RAG," use "RAG."
> If they say "vector search," use "vector search." Mirror their words.

---

## Timing budget

| Block | Time | Why this length |
| --- | --- | --- |
| Problem & impact | 2 min | Hook them on *why this exists*, not the tech |
| Architecture tour | 4 min | One diagram, one breath per box |
| Live demo | 6 min | The thing that convinces — make sure it works |
| Technical decisions defended | 3 min | Two or three you really know cold |
| What I'd improve next | 1 min | Self-awareness signal |
| **Total** | **16 min** | Leaves 14 min for Q&A |

---

## 1. Problem statement (2 min)

> "Researchers and engineers spend an enormous amount of time on the *first
> pass* of a literature review — finding relevant papers, skimming abstracts
> to decide what's worth reading deeply, and synthesizing what a body of work
> says about a topic. For a non-trivial topic, that first pass is 4–6 hours
> just to triage 20–30 papers down to the 5 worth reading. **ResearchAI
> compresses that first pass into minutes.**
>
> The pitch: you type a topic, you get ranked candidates across arXiv,
> PubMed, and Semantic Scholar. You pick the ones that look relevant. The
> system ingests them, and you can then *ask natural-language questions
> across the whole set* and *get a focused literature review* — both
> grounded in retrieved passages with citations, not hallucinated from the
> model's memory."

**Impact framing (use whichever resonates with the interviewer):**
- *Time*: 4–6 hr triage → ~10 min interactive triage. Order-of-magnitude.
- *Cost*: ~$0.001 per ask on Groq llama-3.3-70b vs. $0.01–0.10 on GPT-4
  class models. ~100× cheaper at comparable quality for this RAG workload.
- *Accessibility*: lowers the barrier to engaging with literature outside
  your domain (a CS person reading PubMed; a clinician reading arXiv).

---

## 2. Architecture (4 min)

Have the README architecture diagram open on one screen.

> "There are five components. I'll walk through them in the order data
> flows through them."

**(a) Discovery layer** — `discovery/{arxiv,pubmed,semantic_scholar}.py`
Per-source adapters with a uniform `search(query, limit) -> [DiscoveredPaper]`
contract. Registry-pattern dispatch. **Adding a fourth source is one file.**
This is the answer to "is it just arXiv?" — *no, it's source-agnostic.*

**(b) Preprocessing** — `preprocessing/text_pipeline.py`
Cleans text (regex passes for control chars, URLs, citation markers).
Sentence-aware splitting. Overlapping token-window chunking at **512 tokens
with 50 overlap**, using the *embedding model's own tokenizer* — so chunks
match what the encoder expects exactly. No mid-sentence cuts; 50-token
overlap preserves context across boundaries.

**(c) Embedding + retrieval** — `indexer/faiss_index.py`
**`sentence-transformers/all-MiniLM-L6-v2`** for embeddings: 384-dim, ~80 MB,
runs on CPU in milliseconds. Vectors L2-normalized so an inner-product
FAISS index becomes cosine similarity. **`IndexFlatIP`** — exact search,
right call up to ~1M vectors. Easy upgrade to IVF/HNSW later.

**(d) RAG + summarization** — `rag/qa_chain.py`, `summarizer/summarizer.py`
For a question: embed it → top-k FAISS → format prompt with the retrieved
chunks → **Groq llama-3.3-70b-versatile** completes the answer.
For summarization: rank every sentence in the index by embedding-similarity
to the user's focus, take top N with per-paper diversity cap, send Groq an
extractive bundle to rewrite as a literature review.

**(e) Service layer** — `app.py` FastAPI + `frontend/` Next.js 15
FastAPI exposes `/discover`, `/ingest_papers`, `/search`, `/ask`,
`/summarize`. `/ask` supports SSE streaming. The Next.js + Tailwind UI
makes the whole flow feel like one app instead of a stack of curls.

---

## 3. Live demo script (6 min)

> "Let me show you the flow end-to-end. I have the backend on `:8000` and
> the frontend on `:3000`."

**Step 1 — Discover (1.5 min)**
- Land on `http://localhost:3000`. Point out the three source tabs.
- Type `retrieval augmented generation` → click **arXiv**.
- Show the result cards (title, authors, year, abstract preview, badge).
- Click **PubMed** tab → it re-searches automatically. Show how the venue
  field appears for PubMed but citation count appears for Semantic Scholar.

> "Same UI, three sources, different metadata exposed where relevant.
> That's the adapter pattern paying off."

**Step 2 — Ingest (1 min)**
- Click **Add to index** on 2–3 papers across at least two sources.
- Point out the header pill updating: `Index · 3 papers · 8 chunks`.
- Point out the sidebar populating with paper cards.

> "Each click sends the metadata I already have to `/ingest_papers` — no
> second HTTP fetch. The pipeline chunks the abstract and adds the vectors
> to FAISS, persisting to disk."

**Step 3 — Ask a question (2 min)**
- Type: *"What problem does retrieval-augmented generation solve, and how
  do different methods compare?"*
- The answer streams in (SSE). When it finishes, expand **▸ Sources**.
- Point out: every claim is grounded in retrieved chunks with similarity
  scores.

> "The model doesn't know my corpus. It only sees the question and these
> retrieved chunks. That's the whole RAG bargain — citations are
> trustworthy because the LLM literally can't see anything else."

**Step 4 — Summarize (1.5 min)**
- Click **Summarize all** in the sidebar.
- Change focus to *"evaluation methodology"*. Click **Generate review**.
- Show the literature review + the extractive sentences it ranked.

> "Two-stage: extractive ranking by embedding similarity to the focus,
> then Groq rewrites the extracts into a narrative. The extractive layer
> means I get a sensible fallback even when the LLM is unavailable."

---

## 4. Technical decisions to defend (3 min)

Pick the two or three the interviewer's questions push you toward. Don't
recite all of them.

### Why RAG and not fine-tuning?
- **Cost**: fine-tuning a 70B model on a moving target (new papers daily)
  is prohibitive.
- **Citations**: with RAG you can show where every claim came from. Fine-
  tuned models cannot.
- **Freshness**: index update is seconds; retraining is hours.
- **Failure mode**: when retrieval is empty, the system *says* so instead
  of hallucinating — a critical property for a research tool.

### Why `all-MiniLM-L6-v2`?
- Strong cost/quality trade for sentence-level semantic similarity.
- 384-dim, ~80 MB, CPU-fast. Index 1k chunks in under a second.
- It's the *default* baseline in MTEB-style benchmarks for a reason.
- **Upgrade path**: swap to `bge-large-en-v1.5` (1024-dim) by changing
  one env var. The indexer hot-detects dim from the model.

### Why FAISS `IndexFlatIP` over IVF / HNSW?
- Exact search, no recall trade-off, no training step.
- For portfolio-scale corpora (under a million vectors) the speed is
  totally fine.
- Index of 10k chunks (≈ 500 papers): ~15 MB on disk, <2 ms / query.
- Upgrade is one line: `IndexHNSWFlat(dim, 32)` when needed.

### Why chunk at 512 tokens with 50 overlap?
- 512 fits comfortably inside MiniLM's 512-token max context — chunks
  embed without truncation.
- Sentence-aware splitting prevents mid-sentence cuts.
- 50-token overlap means a fact spanning two chunks is still recoverable
  via either chunk.
- For abstract-sized inputs (200–400 tokens) most papers are one chunk;
  longer texts get clean overlapping windows.

### Why Groq?
- Inference latency: sub-second TTFT for llama-3.3-70b. The streaming
  feels instant.
- Cost: roughly $0.0007 per typical /ask call. ~100× cheaper than GPT-4
  class models for this workload.
- OpenAI-compatible SDK shape, so switching providers is one client init.

### Why a source-adapter pattern over a single mega-fetcher?
- Each source's API is genuinely different (Atom XML, two-step E-utilities,
  REST JSON). A single function would be a switch statement masquerading
  as code.
- The uniform `DiscoveredPaper` dataclass is the contract. Adding bioRxiv,
  CrossRef, or OpenAlex is one file + a registry entry.
- Easier to test in isolation — each adapter is independently mockable.

---

## 5. Problem-solving stories (have one ready)

Pick whichever the conversation naturally surfaces.

### Story A — The scraper was grabbing nav chrome
"During testing I pasted in an arXiv abstract URL and the index ended up
with 'papers' titled `[v1]`, `Access Paper:`, and `Current browse context:`.
**Diagnosis**: my generic scraper fell back to a heuristic that grabs any
element containing a year, which on arXiv pages caught the version label
and sidebar links. **Fix**: I added an arXiv-specific parser that targets
the actual DOM elements (`<h1 class='title'>`, `<blockquote class='abstract'>`),
and I tightened the heuristic's length floor from 40 to 80 characters so it
stops grabbing short widgets. **Lesson**: heuristics need *both* lower and
upper guardrails, and source-specific parsers beat 'one big generic regex'
every time."

### Story B — LangChain 1.x reorganization broke my imports
"Mid-development, LangChain shipped a major version that moved
`langchain.prompts.PromptTemplate` to `langchain_core.prompts`. My code
broke at import time. **Fix**: pinned to `langchain-core` directly and
dropped `langchain` from the dependency tree for the RAG path — I only
needed the prompt template and the retriever interface anyway.
**Lesson**: depend on the smallest interface that does what you need;
big meta-packages turn breaking-change risk into dependency-tree risk."

### Story C — Graceful degradation without an API key
"I designed every layer to do *something* useful even without the LLM key
set. Search works (it's just FAISS). Summarize falls back to extractive
mode. Ask returns the retrieved chunks with a clear note that the LLM
isn't configured. **Why**: a junior dev cloning the repo for the first
time should see real output before signing up for Groq. **Lesson**:
'no key' is a real user state, not an error state."

---

## 6. What I'd build next (1 min)

These are honest, prioritized, scoped — *not* a wishlist.

1. **PDF ingestion.** Right now I index abstracts only. Adding `pypdf` +
   OCR fallback would let me index full papers, which materially changes
   the depth of the QA.
2. **Hybrid retrieval (BM25 + dense).** Dense vectors miss exact-term
   matches (paper names, model names, dataset names). A BM25 second
   retriever, fused at the top-k stage, is a known win on QA over
   technical corpora.
3. **Per-conversation memory.** Right now every `/ask` is stateless. A
   conversational follow-up like "now compare those two" would need a
   short-term memory of which papers the previous turn cited.
4. **Eval harness.** Build a small fixed set of (question, expected
   sources) pairs and measure retrieval recall@5 every time I change
   chunk size, embedding model, or k. Right now I'm flying on vibes.

---

## Q&A prep — anticipated questions

> Read these answers once. They're short on purpose; don't read them in
> the interview.

**Q: Why not use a vector DB like Pinecone, Weaviate, or Qdrant?**
For portfolio scale, FAISS in-process is simpler, free, and faster (no
network hop). The moment I needed multi-tenant isolation, replication,
or a corpus that doesn't fit in RAM, I'd move to Qdrant — its filtering
story is the best of the bunch. The retriever interface is FAISS-internal,
so it's a one-file swap.

**Q: How do you handle hallucination?**
Three layers. (1) Retrieval-only fallback: if FAISS returns nothing, the
LLM is never called. (2) Prompt instructs "use ONLY the context below"
and says "if insufficient, say so." (3) Sources are always returned so
the user can verify. I haven't built a proof-checker layer; that's the
next step for a production system.

**Q: How would you evaluate this?**
Two questions, two evals. (a) *Retrieval*: build a labeled set of
(question, gold-source-papers); measure recall@5 and MRR. (b) *Answer
faithfulness*: use an LLM-as-judge with the question, the retrieved
chunks, and the answer; score whether every claim in the answer is
supported by the chunks. Both can be CI checks.

**Q: How does it scale?**
Bottlenecks in order: embedding throughput (MiniLM is ~5k chunks/sec on a
laptop CPU — fine), FAISS RAM (10M vectors × 384-dim × 4 bytes ≈ 15 GB —
not fine, move to IVF + product quantization), and LLM cost (linear in
queries × k × tokens-per-chunk). Groq makes the LLM the cheap part.

**Q: How would you make this multi-user?**
Per-user index directory, scoped by an auth token. FAISS supports loading
multiple indexes — wrap `State` with a dict keyed by user_id. The real
work is auth + storage abstraction, not the retrieval layer.

**Q: Why Next.js for the frontend?**
Honestly: because Tailwind + a streaming chat UI is what users expect
from an "AI app" now, and Next.js gives me React Server Components,
typed env handling, and a single command to deploy. Streamlit would have
been faster to build but harder to defend as a serious portfolio piece.

**Q: What's the biggest limitation?**
Right now: I index abstracts, not full text. That's enough for "what is
this paper about" questions but not for methodology-specific questions
like "what hyperparameters did they use for training." PDF ingestion
fixes this and is the #1 thing on the next-step list.

**Q: How long did this take?**
~3 weeks part-time. Most of the time was on the discovery layer (each
source's API is its own adventure) and on getting streaming chat to feel
right in the UI. The RAG core was a couple of days.

**Q: How would you change the architecture if you had to handle 100k QPS?**
None of this current architecture survives. I'd put a managed embedding
service (e.g. AWS Bedrock or a self-hosted bge model behind Triton) on
embed; Qdrant or Vespa for the vector store; the LLM call goes through
a cache (any deterministic question is a cache hit, dedup by
question+top-k chunk ids); FastAPI is fine for the orchestration layer.
The principle is the same; the components scale up.

---

## Demo failure modes — what to do if something breaks

**arXiv 429 / timeout.** Switch to PubMed. They almost never rate-limit
unauthenticated traffic for small bursts. *"This is actually a good
illustration of why the adapter pattern matters — when one source is
flaky, the others keep working."*

**Groq slow or errors.** The system degrades gracefully; you'll see the
retrieved chunks instead of a generated answer. *"That graceful
degradation is intentional. The retrieval layer is the trustworthy part;
the LLM is a synthesis convenience."*

**Frontend hot-reload glitch.** Hard refresh (Cmd+Shift+R). Have the
Swagger UI at `:8000/docs` open as backup — you can drive the demo from
there if the UI has a wobble.

**Index empty after fresh boot.** `data/index/` is gitignored. If you've
cloned fresh, ingest 2–3 papers before the call so you're not demoing an
empty state.

---

## One-liner you can lead with

> "I built a multi-source research assistant that turns 'I'm new to topic
> X' into 'I have a curated, queryable corpus and a citation-grounded
> literature review' in under ten minutes."

That's the whole pitch. Everything else is detail.
