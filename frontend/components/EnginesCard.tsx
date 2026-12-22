"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { engineName } from "@/lib/engines";
import { supabase } from "@/lib/supabase";

/**
 * The user's engines: each one's hour meter against its TBO, its status, and the latest
 * entry in its maintenance history. An engine's hours carry from one flight to the next
 * (the engines table), so this is where the life clock is seen across flights. Renders
 * nothing for a user with no engines yet.
 */
type EngineRow = {
  id: number; name: string; engine_model: string; engine_hours: number;
  tbo_hours: number; status: string; scenario: string | null;
};
type EventRow = { engine_id: number; engine_hours: number; level: string; subject: string; created_at: string };

const LEVEL_TONE: Record<string, string> = { warning: "text-[#ff9a72]", caution: "text-[#ffd27a]" };

export default function EnginesCard() {
  const [engines, setEngines] = useState<EngineRow[]>([]);
  const [latest, setLatest] = useState<Record<number, EventRow>>({});

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data: auth } = await supabase.auth.getSession();
      if (!auth.session || cancelled) return;      // a guest is already on the way to /login
      // RLS scopes both tables to the signed-in user's own engines.
      const { data: rows } = await supabase
        .from("engines")
        .select("id, name, engine_model, engine_hours, tbo_hours, status, scenario")
        .order("updated_at", { ascending: false })
        .limit(12);
      const list = (rows as EngineRow[] | null) ?? [];
      if (cancelled || list.length === 0) return;
      setEngines(list);
      const { data: events } = await supabase
        .from("maintenance_events")
        .select("engine_id, engine_hours, level, subject, created_at")
        .in("engine_id", list.map((e) => e.id))
        .order("created_at", { ascending: false })
        .limit(50);
      const byEngine: Record<number, EventRow> = {};
      for (const ev of (events as EventRow[] | null) ?? []) byEngine[ev.engine_id] ??= ev;
      if (!cancelled) setLatest(byEngine);
    })();
    return () => { cancelled = true; };
  }, []);

  if (engines.length === 0) return null;

  return (
    <section className="mt-14">
      <h2 className="h2">Your engines</h2>
      <p className="lead">Each engine keeps its hour meter and its faults from flight to flight. Continue one from the cockpit&apos;s engine menu.</p>
      <ul className="mt-6 grid gap-x-10 md:grid-cols-2">
        {engines.map((e) => {
          const life = Math.max(0, Math.min(1, e.engine_hours / e.tbo_hours));
          const ev = latest[e.id];
          return (
            <li key={e.id} className="border-t border-outline-variant/50 py-5">
              <div className="flex items-baseline justify-between gap-3">
                <p className="h3">{e.name} <span className="ml-1 text-sm font-normal text-on-surface-variant">{engineName(e.engine_model)}</span></p>
                <span className={`chip ${e.status === "worn_out" ? "chip-bad" : "chip-ok"}`}>{e.status.replace(/_/g, " ")}</span>
              </div>
              <p className="mt-3 tabular-nums text-on-surface-variant"><span className="num text-2xl">{e.engine_hours.toFixed(1)}</span> of {e.tbo_hours.toFixed(0)} h to overhaul</p>
              <div className="mt-2 h-1 origin-left rounded-full" aria-hidden style={{ transform: `scaleX(${life})`, background: life > 0.85 ? "#ff6a4d" : "var(--color-tertiary)" }} />
              {ev && <p className={`mt-3 text-sm ${LEVEL_TONE[ev.level] ?? "text-on-surface-variant"}`}>{ev.level} at {ev.engine_hours.toFixed(1)} h: {ev.subject}</p>}
              <Link href={`/simulate?engine=${e.engine_model}`} className="link mt-3 py-1 text-sm">Fly this engine <ArrowRight size={14} aria-hidden /></Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
