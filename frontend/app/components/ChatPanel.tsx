"use client";

import { useEffect, useRef, useState } from "react";
import { SearchHit, streamAnswer } from "../lib/api";

type Message =
  | { role: "user"; id: string; content: string }
  | {
      role: "assistant";
      id: string;
      content: string;
      sources: SearchHit[];
      streaming: boolean;
      model: string | null;
      error?: string | null;
    };

const SUGGESTED = [
  "What methods does this group propose for long-document modeling?",
  "Summarize the main contributions of the most recent paper.",
  "What datasets are used for evaluation across these papers?",
];

export default function ChatPanel({
  hasIndex,
}: {
  hasIndex: boolean;
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    const question = input.trim();
    if (!question || streaming) return;

    const userId = crypto.randomUUID();
    const assistantId = crypto.randomUUID();

    setMessages((prev) => [
      ...prev,
      { role: "user", id: userId, content: question },
      {
        role: "assistant",
        id: assistantId,
        content: "",
        sources: [],
        streaming: true,
        model: null,
      },
    ]);
    setInput("");
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAnswer(question, 5, (event) => {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId && msg.role === "assistant"
              ? applyEvent(msg, event)
              : msg,
          ),
        );
      }, controller.signal);
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantId && msg.role === "assistant"
            ? {
                ...msg,
                streaming: false,
                error: err instanceof Error ? err.message : String(err),
              }
            : msg,
        ),
      );
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  }

  function handleCancel() {
    abortRef.current?.abort();
  }

  return (
    <section className="flex h-full min-h-0 flex-1 flex-col">
      <div className="flex-1 overflow-y-auto px-6 py-6 scroll-shadow">
        {messages.length === 0 ? (
          <EmptyState hasIndex={hasIndex} onPick={(q) => setInput(q)} />
        ) : (
          <div className="mx-auto flex max-w-3xl flex-col gap-6">
            {messages.map((message) =>
              message.role === "user" ? (
                <UserBubble key={message.id} content={message.content} />
              ) : (
                <AssistantBubble key={message.id} message={message} />
              ),
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <form
        onSubmit={handleSubmit}
        className="border-t border-ink-800/60 bg-ink-950/60 px-6 py-4"
      >
        <div className="mx-auto flex max-w-3xl items-end gap-3">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e as unknown as React.FormEvent);
              }
            }}
            placeholder={
              hasIndex
                ? "Ask anything about the indexed papers…"
                : "Ingest a publication page first, then ask away…"
            }
            rows={1}
            className="min-h-[44px] max-h-40 flex-1 resize-none rounded-xl border border-ink-800 bg-ink-900/60 px-4 py-3 text-sm leading-relaxed text-ink-100 placeholder:text-ink-500 focus:border-accent-500 focus:outline-none focus:ring-1 focus:ring-accent-500"
          />
          {streaming ? (
            <button
              type="button"
              onClick={handleCancel}
              className="rounded-xl border border-ink-700 px-4 py-3 text-sm text-ink-200 hover:border-ink-500"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="rounded-xl bg-accent-600 px-4 py-3 text-sm font-medium text-ink-50 transition hover:bg-accent-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Ask
            </button>
          )}
        </div>
      </form>
    </section>
  );
}

function applyEvent(
  msg: Extract<Message, { role: "assistant" }>,
  event:
    | { type: "sources"; sources: SearchHit[] }
    | { type: "answer"; delta: string }
    | { type: "error"; detail: string }
    | { type: "done"; model: string | null },
): Message {
  if (event.type === "sources") {
    return { ...msg, sources: event.sources };
  }
  if (event.type === "answer") {
    return { ...msg, content: msg.content + event.delta };
  }
  if (event.type === "error") {
    return { ...msg, streaming: false, error: event.detail };
  }
  return { ...msg, streaming: false, model: event.model };
}

function UserBubble({ content }: { content: string }) {
  return (
    <div className="ml-auto max-w-[90%] rounded-2xl rounded-br-sm bg-accent-600/30 px-4 py-3 text-sm leading-relaxed text-ink-50 ring-1 ring-accent-500/30">
      {content}
    </div>
  );
}

function AssistantBubble({
  message,
}: {
  message: Extract<Message, { role: "assistant" }>;
}) {
  return (
    <div className="mr-auto max-w-[95%] space-y-3">
      <div className="rounded-2xl rounded-bl-sm border border-ink-800 bg-ink-900/70 px-4 py-3 text-sm leading-relaxed text-ink-100 shadow-lg shadow-black/20">
        {message.content || (
          <span className="inline-flex items-center gap-2 text-ink-400">
            <Spinner /> thinking…
          </span>
        )}
        {message.streaming && message.content && (
          <span className="ml-1 inline-block h-3 w-1.5 -mb-0.5 animate-pulse bg-accent-400" />
        )}
        {message.error && (
          <div className="mt-3 rounded-md border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-200">
            {message.error}
          </div>
        )}
      </div>
      {message.sources.length > 0 && (
        <Sources sources={message.sources} model={message.model} />
      )}
    </div>
  );
}

function Sources({
  sources,
  model,
}: {
  sources: SearchHit[];
  model: string | null;
}) {
  return (
    <details className="group rounded-xl border border-ink-800 bg-ink-900/30 px-4 py-2 text-xs">
      <summary className="cursor-pointer list-none text-ink-300">
        <span className="text-ink-400">Sources</span>
        <span className="ml-2 text-ink-500">
          {sources.length} chunk{sources.length === 1 ? "" : "s"}
          {model ? ` · via ${model}` : ""}
        </span>
        <span className="ml-2 text-ink-500 group-open:hidden">▸</span>
        <span className="ml-2 hidden text-ink-500 group-open:inline">▾</span>
      </summary>
      <ul className="mt-3 space-y-2">
        {sources.map((source, idx) => (
          <li
            key={`${source.paper_id ?? "src"}-${source.chunk_id ?? idx}`}
            className="rounded-lg border border-ink-800/70 bg-ink-950/60 p-3"
          >
            <div className="flex items-center justify-between text-[11px] text-ink-400">
              <span className="font-medium text-ink-200">
                [{idx + 1}] {source.title ?? source.paper_id ?? "Source"}
              </span>
              <span>score {source.score.toFixed(3)}</span>
            </div>
            <p className="mt-1 line-clamp-4 text-ink-300">{source.text}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

function EmptyState({
  hasIndex,
  onPick,
}: {
  hasIndex: boolean;
  onPick: (q: string) => void;
}) {
  return (
    <div className="mx-auto max-w-2xl pt-10 text-center">
      <h1 className="bg-gradient-to-r from-accent-400 to-pink-400 bg-clip-text text-4xl font-semibold text-transparent">
        Ask the corpus.
      </h1>
      <p className="mt-3 text-sm text-ink-400">
        ResearchAI ingests publication pages, indexes them with FAISS and{" "}
        <code className="font-mono text-ink-200">all-MiniLM-L6-v2</code>{" "}
        embeddings, and answers with Groq-powered retrieval-augmented
        generation.
      </p>

      <div className="mt-8 grid gap-3 text-left sm:grid-cols-3">
        {SUGGESTED.map((suggestion) => (
          <button
            key={suggestion}
            disabled={!hasIndex}
            onClick={() => onPick(suggestion)}
            className="rounded-xl border border-ink-800 bg-ink-900/30 p-3 text-sm text-ink-300 transition hover:border-accent-500 hover:text-ink-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {suggestion}
          </button>
        ))}
      </div>

      {!hasIndex && (
        <div className="mt-6 rounded-lg border border-dashed border-ink-800 px-4 py-3 text-xs text-ink-500">
          The index is empty. Use the sidebar to scrape a publication page first.
        </div>
      )}
    </div>
  );
}

function Spinner() {
  return (
    <span className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-ink-500 border-t-accent-400" />
  );
}
