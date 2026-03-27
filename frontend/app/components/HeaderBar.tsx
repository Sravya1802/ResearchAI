"use client";

import { HealthPayload } from "../lib/api";

type Props = {
  health: HealthPayload | null;
};

export default function HeaderBar({ health }: Props) {
  return (
    <header className="flex items-center justify-between px-6 py-4 border-b border-ink-800/60 backdrop-blur">
      <div className="flex items-center gap-3">
        <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-accent-500 to-pink-500 grid place-items-center font-bold text-ink-50 shadow-lg shadow-accent-500/30">
          R
        </div>
        <div>
          <div className="text-lg font-semibold tracking-tight text-ink-50">
            ResearchAI
          </div>
          <div className="text-xs text-ink-400">
            Scrape · Index · Ask · Summarize
          </div>
        </div>
      </div>
      <div className="flex items-center gap-3 text-xs">
        <Pill
          label="Groq"
          tone={health?.has_groq ? "ok" : "warn"}
          value={health?.has_groq ? "connected" : "no key"}
        />
        <Pill
          label="Index"
          tone={health && health.indexed_chunks > 0 ? "ok" : "muted"}
          value={
            health
              ? `${health.papers} papers · ${health.indexed_chunks} chunks`
              : "—"
          }
        />
        <Pill
          label="Model"
          tone="muted"
          value={health?.model ?? "—"}
        />
      </div>
    </header>
  );
}

function Pill({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone: "ok" | "warn" | "muted";
}) {
  const dot =
    tone === "ok"
      ? "bg-emerald-400"
      : tone === "warn"
        ? "bg-amber-400"
        : "bg-ink-500";
  return (
    <div className="flex items-center gap-2 rounded-full border border-ink-800 bg-ink-900/60 px-3 py-1">
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      <span className="text-ink-400">{label}</span>
      <span className="text-ink-200">{value}</span>
    </div>
  );
}
