export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

export type SearchHit = {
  title: string | null;
  paper_id: string | null;
  chunk_id: number | null;
  score: number;
  text: string;
};

export type HealthPayload = {
  status: string;
  indexed_chunks: number;
  papers: number;
  has_groq: boolean;
  model: string;
};

export type PaperRow = {
  paper_id: string | null;
  title: string | null;
  url: string | null;
  year: number | null;
  chunk_count: number;
};

export type AskPayload = {
  question: string;
  answer: string;
  model: string | null;
  sources: SearchHit[];
};

export type SummarizePayload = {
  focus: string;
  summary: string;
  extractive_sentences: string[];
  covered_papers: string[];
  model: string | null;
};

async function jsonRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!response.ok) {
    let detail: string;
    try {
      const body = await response.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      detail = await response.text();
    }
    throw new Error(`${response.status} ${response.statusText}: ${detail}`);
  }
  return response.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthPayload> {
  return jsonRequest<HealthPayload>("/health", { method: "GET" });
}

export function fetchPapers(): Promise<PaperRow[]> {
  return jsonRequest<PaperRow[]>("/papers", { method: "GET" });
}

export function ingestUrls(
  urls: string[],
  useSelenium = false,
): Promise<{ papers_scraped: number; chunks_indexed: number; titles: string[] }> {
  return jsonRequest("/ingest", {
    method: "POST",
    body: JSON.stringify({ urls, use_selenium: useSelenium }),
  });
}

export type DiscoverSource = "arxiv" | "pubmed" | "semantic_scholar";

export type DiscoverHit = {
  source: DiscoverSource;
  external_id: string;
  title: string;
  authors: string[];
  year: number | null;
  abstract: string;
  url: string;
  categories: string[];
  venue: string | null;
  citation_count: number | null;
  already_indexed: boolean;
};

export async function discoverPapers(
  query: string,
  source: DiscoverSource = "arxiv",
  limit = 8,
): Promise<{ source: DiscoverSource; query: string; results: DiscoverHit[] }> {
  const params = new URLSearchParams({
    q: query,
    source,
    limit: String(limit),
  });
  return jsonRequest(`/discover?${params.toString()}`, { method: "GET" });
}

export function ingestDiscoverHits(
  hits: DiscoverHit[],
): Promise<{ papers_scraped: number; chunks_indexed: number; titles: string[] }> {
  return jsonRequest("/ingest_papers", {
    method: "POST",
    body: JSON.stringify({ papers: hits }),
  });
}

export function searchChunks(query: string, k = 5) {
  return jsonRequest<{ query: string; results: SearchHit[] }>("/search", {
    method: "POST",
    body: JSON.stringify({ query, k }),
  });
}

export function askQuestion(
  question: string,
  k = 5,
): Promise<AskPayload> {
  return jsonRequest<AskPayload>("/ask", {
    method: "POST",
    body: JSON.stringify({ question, k, stream: false }),
  });
}

export type StreamEvent =
  | { type: "sources"; sources: SearchHit[] }
  | { type: "answer"; delta: string }
  | { type: "error"; detail: string }
  | { type: "done"; model: string | null };

export async function streamAnswer(
  question: string,
  k: number,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, k, stream: true }),
    signal,
  });
  if (!response.ok || !response.body) {
    throw new Error(`Stream failed: ${response.status} ${response.statusText}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 2);
      if (!rawEvent.startsWith("data:")) continue;
      const payload = rawEvent.slice(5).trim();
      if (!payload) continue;
      try {
        onEvent(JSON.parse(payload) as StreamEvent);
      } catch {
        // skip malformed event
      }
    }
  }
}

export function summarize(
  focus: string,
  maxSentences = 12,
  paperId?: string,
): Promise<SummarizePayload> {
  return jsonRequest<SummarizePayload>("/summarize", {
    method: "POST",
    body: JSON.stringify({
      focus,
      max_sentences: maxSentences,
      paper_id: paperId,
    }),
  });
}
