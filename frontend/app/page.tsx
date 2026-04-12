"use client";

import { useCallback, useEffect, useState } from "react";
import ChatPanel from "./components/ChatPanel";
import HeaderBar from "./components/HeaderBar";
import Sidebar from "./components/Sidebar";
import SummaryDrawer from "./components/SummaryDrawer";
import { fetchHealth, fetchPapers, HealthPayload, PaperRow } from "./lib/api";

export default function Home() {
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [papers, setPapers] = useState<PaperRow[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerPaper, setDrawerPaper] = useState<string | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [h, p] = await Promise.all([fetchHealth(), fetchPapers()]);
      setHealth(h);
      setPapers(p);
      setBootError(null);
    } catch (err) {
      setBootError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return (
    <main className="flex h-screen flex-col">
      <HeaderBar health={health} />
      {bootError && (
        <div className="border-b border-red-500/30 bg-red-500/10 px-6 py-2 text-xs text-red-200">
          Cannot reach API at <code>{health ? "" : ""}</code> — {bootError}. Is{" "}
          <code className="font-mono">uvicorn app:app --reload</code> running?
        </div>
      )}
      <div className="flex flex-1 min-h-0">
        <Sidebar
          papers={papers}
          onIngest={refresh}
          onSummarize={(paperId) => {
            setDrawerPaper(paperId);
            setDrawerOpen(true);
          }}
        />
        <ChatPanel
          hasIndex={(health?.indexed_chunks ?? 0) > 0}
          onIngest={refresh}
        />
      </div>
      <SummaryDrawer
        paperId={drawerPaper}
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
      />
    </main>
  );
}
