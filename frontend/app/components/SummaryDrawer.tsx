"use client";

import { useState } from "react";
import { summarize, SummarizePayload } from "../lib/api";

type Props = {
  paperId: string | null;
  open: boolean;
  onClose: () => void;
};

export default function SummaryDrawer({ paperId, open, onClose }: Props) {
  const [focus, setFocus] = useState("key findings and methods");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<SummarizePayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const payload = await summarize(focus, 12, paperId ?? undefined);
      setResult(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-30 flex justify-end bg-black/40 backdrop-blur-sm">
      <div className="flex h-full w-full max-w-xl flex-col border-l border-ink-800 bg-ink-950 shadow-2xl">
        <div className="flex items-center justify-between border-b border-ink-800 px-6 py-4">
          <div>
            <h2 className="text-lg font-semibold text-ink-50">
              Literature review
            </h2>
            <p className="text-xs text-ink-400">
              {paperId ? `Scoped to paper · ${paperId}` : "Across all indexed papers"}
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-md border border-ink-800 px-2 py-1 text-xs text-ink-400 hover:border-ink-600 hover:text-ink-200"
          >
            Close
          </button>
        </div>

        <div className="space-y-3 px-6 py-4">
          <label className="text-xs uppercase tracking-widest text-ink-400">
            Focus
          </label>
          <input
            value={focus}
            onChange={(e) => setFocus(e.target.value)}
            className="w-full rounded-lg border border-ink-800 bg-ink-900/60 px-3 py-2 text-sm text-ink-100 focus:border-accent-500 focus:outline-none focus:ring-1 focus:ring-accent-500"
          />
          <button
            onClick={run}
            disabled={busy || !focus.trim()}
            className="rounded-lg bg-accent-600 px-3 py-2 text-sm font-medium text-ink-50 hover:bg-accent-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {busy ? "Summarizing…" : "Generate review"}
          </button>
          {error && (
            <div className="rounded-md border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-200">
              {error}
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto px-6 pb-6 scroll-shadow">
          {result ? (
            <div className="space-y-4 text-sm text-ink-200">
              <div className="rounded-xl border border-ink-800 bg-ink-900/40 p-4 whitespace-pre-wrap leading-relaxed">
                {result.summary}
              </div>
              {result.covered_papers.length > 0 && (
                <div>
                  <div className="text-xs uppercase tracking-widest text-ink-400">
                    Covered papers
                  </div>
                  <ul className="mt-2 flex flex-wrap gap-2 text-xs">
                    {result.covered_papers.map((paper) => (
                      <li
                        key={paper}
                        className="rounded-full border border-ink-800 bg-ink-900/60 px-3 py-1 text-ink-200"
                      >
                        {paper}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="text-[11px] text-ink-500">
                Model: {result.model ?? "extractive only (no GROQ_API_KEY)"} ·{" "}
                {result.extractive_sentences.length} extractive sentences
                considered.
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-ink-800 px-4 py-12 text-center text-xs text-ink-500">
              Set a focus and run a summary to see results here.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
