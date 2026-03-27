# ResearchAI · Frontend

Next.js 15 + Tailwind chat UI for the ResearchAI FastAPI backend.

## Run

```bash
cd frontend
cp .env.example .env.local   # adjust NEXT_PUBLIC_API_BASE if needed
npm install
npm run dev
```

Then open http://localhost:3000.

The backend must be running on the URL set in `NEXT_PUBLIC_API_BASE`
(default `http://127.0.0.1:8000`). Start it from the project root with:

```bash
uvicorn app:app --reload
```

## What's inside

- `app/page.tsx` — shell with header, sidebar, chat panel, summary drawer.
- `app/components/ChatPanel.tsx` — streaming chat UI with source citations.
- `app/components/Sidebar.tsx` — ingest form + indexed paper list.
- `app/components/SummaryDrawer.tsx` — literature review panel.
- `app/lib/api.ts` — typed fetch client (search / ask / summarize / ingest).
