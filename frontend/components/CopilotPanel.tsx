"use client";
import { useState } from "react";
import { API } from "@/lib/api";

type Msg = { q: string; a: string; source: "groq" | "local" };
const CHIPS = ["Why is oil pressure dropping?", "Can I fly today?"];
const KEEP = 10;

// Advisory chat: POST /copilot { question }. History lives in component state only.
export default function CopilotPanel() {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function ask(question: string) {
    const q = question.trim().slice(0, 500);
    if (!q || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`${API}/copilot`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }),
      });
      if (!res.ok) throw new Error(String(res.status));
      const body = await res.json();
      setMsgs((m) => [...m, { q, a: body.answer, source: body.source }].slice(-KEEP));
      setText("");
    } catch {
      setError("Copilot unavailable");
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="panel-shell mt-2 p-2.5 md:p-3.5" aria-label="Copilot">
      <div className="text-[7px] uppercase tracking-[0.11em] text-[#bca18e] md:text-[9px]">Copilot - advisory only</div>
      <ul aria-live="polite" className="mt-1 space-y-1.5 text-[9px] text-[#d9c4b4] md:text-[11px]">
        {msgs.map((m, i) => (
          <li key={i}>
            <div className="text-[#aa8f7f]">{m.q}</div>
            <div>{m.a}</div>
            <span className="text-[7px] uppercase tracking-[0.1em] text-[#e68450] md:text-[8px]">
              {m.source === "groq" ? "grounded in live data" : "offline answer"}
            </span>
          </li>
        ))}
      </ul>
      {error && <div role="alert" className="mt-1 text-[9px] text-[#ff7a6b] md:text-[11px]">{error}</div>}
      <div className="mt-1.5 flex flex-wrap gap-1">
        {CHIPS.map((c) => (
          <button key={c} type="button" disabled={busy} onClick={() => ask(c)}
            className="border border-[#2a201b] px-1.5 py-0.5 text-[8px] text-[#e68450] hover:bg-[#2a201b] disabled:opacity-50 md:text-[9px]">{c}</button>
        ))}
      </div>
      <form className="mt-1.5 flex gap-1" onSubmit={(e) => { e.preventDefault(); ask(text); }}>
        <input aria-label="Ask the engine" value={text} maxLength={500} onChange={(e) => setText(e.target.value)}
          className="min-w-0 flex-1 border border-[#2a201b] bg-transparent px-1.5 py-0.5 text-[9px] text-[#d9c4b4] md:text-[11px]" />
        <button type="submit" disabled={busy || !text.trim()}
          className="border border-[#2a201b] px-1.5 py-0.5 text-[8px] text-[#e68450] hover:bg-[#2a201b] disabled:opacity-50 md:text-[9px]">
          {busy ? "..." : "Ask"}
        </button>
      </form>
    </aside>
  );
}
