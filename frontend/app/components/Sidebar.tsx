"use client";

import { useState } from "react";
import { ingestUrls, PaperRow } from "../lib/api";

type Props = {
  papers: PaperRow[];
  onIngest: () => Promise<void> | void;
  onSummarize: (paperId: string | null) => void;
};

export default function Sidebar({ papers, onIngest, onSummarize }: Props) {
  const [url, setUrl] = useState("");
  const [useSelenium, setUseSelenium] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleIngest(event: React.FormEvent) {
    event.preventDefault();
    if (!url.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await ingestUrls([url.trim()], useSelenium);
      setUrl("");
      await onIngest();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="flex h-full w-80 flex-col border-r border-ink-800/60 bg-ink-950/40">
      <div className="px-5 pt-5">
        <h2 className="text-xs uppercase tracking-widest text-ink-400">
          Ingest publications
        </h2>
        <form onSubmit={handleIngest} className="mt-3 space-y-2">
          <input
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="https://example.edu/~prof/pubs.html"
            className="w-full rounded-lg border border-ink-800 bg-ink-900/60 px-3 py-2 text-sm placeholder:text-ink-500 focus:border-accent-500 focus:outline-none focus:ring-1 focus:ring-accent-500"
          />
          <label className="flex items-center gap-2 text-xs text-ink-400">
            <input
              type="checkbox"
              checked={useSelenium}
              onChange={(e) => setUseSelenium(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-ink-700 bg-ink-900 accent-accent-500"
            />
            Render with Selenium (JS-heavy pages)
          </label>
          <button
            type="submit"
            disabled={busy || !url.trim()}
            className="w-full rounded-lg bg-accent-600 px-3 py-2 text-sm font-medium text-ink-50 transition hover:bg-accent-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {busy ? "Ingesting…" : "Scrape & index"}
          </button>
          {error && (
            <div className="rounded-md border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-200">
              {error}
            </div>
          )}
        </form>
      </div>

      <div className="mt-6 flex-1 overflow-y-auto px-5 pb-5 scroll-shadow">
        <div className="flex items-center justify-between">
          <h2 className="text-xs uppercase tracking-widest text-ink-400">
            Indexed papers
          </h2>
          <button
            onClick={() => onSummarize(null)}
            className="rounded-md border border-ink-800 px-2 py-1 text-xs text-ink-300 hover:border-accent-500 hover:text-ink-50"
          >
            Summarize all
          </button>
        </div>

        {papers.length === 0 ? (
          <div className="mt-3 rounded-lg border border-dashed border-ink-800 px-3 py-6 text-center text-xs text-ink-500">
            No papers indexed yet. Scrape a publication page above.
          </div>
        ) : (
          <ul className="mt-3 space-y-2">
            {papers.map((paper) => (
              <li
                key={paper.paper_id ?? paper.title}
                className="rounded-lg border border-ink-800 bg-ink-900/40 p-3"
              >
                <div className="line-clamp-2 text-sm font-medium text-ink-100">
                  {paper.title ?? "Untitled"}
                </div>
                <div className="mt-1 flex items-center justify-between text-[11px] text-ink-500">
                  <span>
                    {paper.year ? `${paper.year} · ` : ""}
                    {paper.chunk_count} chunk{paper.chunk_count === 1 ? "" : "s"}
                  </span>
                  <button
                    onClick={() => onSummarize(paper.paper_id)}
                    className="text-accent-400 hover:text-accent-300"
                  >
                    Summarize
                  </button>
                </div>
                {paper.url && (
                  <a
                    href={paper.url}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-1 block truncate text-[11px] text-ink-500 hover:text-ink-300"
                  >
                    {paper.url}
                  </a>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </aside>
  );
}
