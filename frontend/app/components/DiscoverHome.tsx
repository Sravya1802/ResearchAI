"use client";

import { useState } from "react";
import {
  DiscoverHit,
  DiscoverSource,
  discoverPapers,
  ingestDiscoverHits,
} from "../lib/api";

type Props = {
  onIngest: () => Promise<void> | void;
  onAskSuggestion: (question: string) => void;
  hasIndex: boolean;
};

type SourceOption = {
  key: DiscoverSource;
  label: string;
  hint: string;
  placeholder: string;
};

const SOURCES: SourceOption[] = [
  {
    key: "arxiv",
    label: "arXiv",
    hint: "CS / AI / physics preprints",
    placeholder: "e.g. retrieval augmented generation, long-document attention…",
  },
  {
    key: "pubmed",
    label: "PubMed",
    hint: "Biomedical & life sciences",
    placeholder: "e.g. mRNA vaccine efficacy, CRISPR gene therapy…",
  },
  {
    key: "semantic_scholar",
    label: "Semantic Scholar",
    hint: "Cross-domain · with citations",
    placeholder: "e.g. graph neural network for chemistry, fairness in ML…",
  },
];

const ASK_SUGGESTIONS = [
  "Summarize the main contributions across these papers.",
  "What datasets are used for evaluation?",
  "Compare the methods proposed in these papers.",
];

export default function DiscoverHome({
  onIngest,
  onAskSuggestion,
  hasIndex,
}: Props) {
  const [source, setSource] = useState<DiscoverSource>("arxiv");
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<DiscoverHit[] | null>(null);
  const [adding, setAdding] = useState<Record<string, boolean>>({});
  const [added, setAdded] = useState<Record<string, boolean>>({});

  const activeSource = SOURCES.find((s) => s.key === source) ?? SOURCES[0];

  function resultKey(hit: DiscoverHit) {
    return `${hit.source}:${hit.external_id}`;
  }

  async function runSearch(nextSource: DiscoverSource = source, topic?: string) {
    const q = (topic ?? query).trim();
    if (!q) return;
    setQuery(q);
    setSource(nextSource);
    setBusy(true);
    setError(null);
    setResults(null);
    try {
      const payload = await discoverPapers(q, nextSource, 8);
      setResults(payload.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function addToIndex(hit: DiscoverHit) {
    const key = resultKey(hit);
    setAdding((prev) => ({ ...prev, [key]: true }));
    setError(null);
    try {
      await ingestDiscoverHits([hit]);
      setAdded((prev) => ({ ...prev, [key]: true }));
      await onIngest();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAdding((prev) => ({ ...prev, [key]: false }));
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-2 pt-10">
      <div className="text-center">
        <h1 className="text-4xl font-semibold tracking-tight text-accent-300">
          Search the literature.
        </h1>
        <p className="mt-3 text-sm text-ink-400">
          Find papers across arXiv, PubMed, and Semantic Scholar. Add the
          relevant ones to your local index, then ask questions or generate a
          literature review.
        </p>
      </div>

      <div className="mt-8 flex flex-wrap items-center gap-2">
        {SOURCES.map((option) => (
          <button
            key={option.key}
            onClick={() => {
              setSource(option.key);
              if (query.trim()) runSearch(option.key);
            }}
            className={`rounded-full border px-3 py-1.5 text-xs transition ${
              source === option.key
                ? "border-accent-500 bg-accent-500/15 text-accent-200"
                : "border-ink-800 bg-ink-900/40 text-ink-300 hover:border-ink-600 hover:text-ink-100"
            }`}
            title={option.hint}
          >
            {option.label}
            <span className="ml-2 text-[10px] text-ink-500">{option.hint}</span>
          </button>
        ))}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          runSearch();
        }}
        className="mt-3 flex gap-2"
      >
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={activeSource.placeholder}
          className="flex-1 rounded-xl border border-ink-800 bg-ink-900/60 px-4 py-3 text-sm text-ink-100 placeholder:text-ink-500 focus:border-accent-500 focus:outline-none focus:ring-1 focus:ring-accent-500"
        />
        <button
          type="submit"
          disabled={busy || !query.trim()}
          className="rounded-xl bg-accent-600 px-4 py-3 text-sm font-medium text-ink-50 hover:bg-accent-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? "Searching…" : `Search ${activeSource.label}`}
        </button>
      </form>

      {error && (
        <div className="mt-4 rounded-md border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-200">
          {error}
        </div>
      )}

      <div className="mt-6 space-y-3">
        {busy && (
          <div className="rounded-xl border border-ink-800 bg-ink-900/40 px-4 py-6 text-center text-sm text-ink-400">
            Searching {activeSource.label} for “{query}”…
          </div>
        )}

        {results?.length === 0 && !busy && (
          <div className="rounded-xl border border-dashed border-ink-800 px-4 py-6 text-center text-sm text-ink-500">
            No matches on {activeSource.label} for “{query}”. Try a different
            phrasing or another source.
          </div>
        )}

        {results?.map((hit) => {
          const key = resultKey(hit);
          return (
            <ResultCard
              key={key}
              hit={hit}
              isAdding={!!adding[key]}
              isAdded={!!added[key] || hit.already_indexed}
              onAdd={() => addToIndex(hit)}
            />
          );
        })}
      </div>

      {hasIndex && (
        <div className="mt-10">
          <div className="text-xs uppercase tracking-widest text-ink-400">
            Ready to query
          </div>
          <div className="mt-3 grid gap-3 sm:grid-cols-3">
            {ASK_SUGGESTIONS.map((suggestion) => (
              <button
                key={suggestion}
                onClick={() => onAskSuggestion(suggestion)}
                className="rounded-xl border border-ink-800 bg-ink-900/30 p-3 text-left text-sm text-ink-300 transition hover:border-accent-500 hover:text-ink-100"
              >
                {suggestion}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function ResultCard({
  hit,
  isAdding,
  isAdded,
  onAdd,
}: {
  hit: DiscoverHit;
  isAdding: boolean;
  isAdded: boolean;
  onAdd: () => void;
}) {
  return (
    <article className="rounded-xl border border-ink-800 bg-ink-900/40 p-4 transition hover:border-ink-700">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <a
            href={hit.url}
            target="_blank"
            rel="noreferrer"
            className="block text-base font-medium text-ink-100 hover:text-accent-300"
          >
            {hit.title}
          </a>
          <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-ink-400">
            <SourceBadge source={hit.source} />
            <span className="truncate">
              {hit.authors.slice(0, 4).join(", ")}
              {hit.authors.length > 4 ? ` +${hit.authors.length - 4}` : ""}
            </span>
            {hit.year && (
              <>
                <span className="text-ink-700">·</span>
                <span>{hit.year}</span>
              </>
            )}
            {hit.venue && (
              <>
                <span className="text-ink-700">·</span>
                <span className="italic">{hit.venue}</span>
              </>
            )}
            {typeof hit.citation_count === "number" && hit.citation_count > 0 && (
              <>
                <span className="text-ink-700">·</span>
                <span>{hit.citation_count.toLocaleString()} citations</span>
              </>
            )}
          </div>
        </div>
        <button
          onClick={onAdd}
          disabled={isAdding || isAdded}
          className={`shrink-0 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
            isAdded
              ? "border border-accent-500/40 bg-accent-500/10 text-accent-300"
              : "bg-accent-600 text-ink-50 hover:bg-accent-500 disabled:opacity-60"
          }`}
        >
          {isAdded ? "Indexed ✓" : isAdding ? "Adding…" : "Add to index"}
        </button>
      </div>
      <p className="mt-3 line-clamp-3 text-sm leading-relaxed text-ink-300">
        {hit.abstract}
      </p>
    </article>
  );
}

function SourceBadge({ source }: { source: DiscoverHit["source"] }) {
  const label =
    source === "pubmed"
      ? "PubMed"
      : source === "semantic_scholar"
        ? "S2"
        : "arXiv";
  return (
    <span className="rounded-md border border-ink-800 bg-ink-950/60 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-400">
      {label}
    </span>
  );
}
