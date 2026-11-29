"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { API } from "@/lib/api";
import { formatClock, type Forecast } from "@/lib/forecast";

const POLL_MS = 15_000;

// Future-fork forecast: POST /forecast while the advisory/AI says trouble, every 15 s.
export default function ForecastPanel({ active, trigger }: { active: boolean; trigger: boolean }) {
  const [data, setData] = useState<Forecast | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inflight = useRef<AbortController | null>(null);
  const lastRun = useRef(0);
  const live = useRef(false);

  const run = useCallback(async () => {
    if (inflight.current) return; // one request at a time
    const ctl = new AbortController();
    inflight.current = ctl;
    lastRun.current = Date.now();
    const startedLive = live.current;
    try {
      const res = await fetch(`${API}/forecast`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: "{}", signal: ctl.signal,
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : `forecast failed (${res.status})`);
      if (!Array.isArray(body.lines) || !Array.isArray(body.options)) throw new Error("forecast unavailable");
      if (startedLive && !live.current) return; // trouble cleared while in flight: drop the stale advice
      setData(body as Forecast);
      setError(null);
    } catch (e) {
      if (!ctl.signal.aborted) setError(e instanceof Error ? e.message : "forecast failed");
    } finally {
      if (inflight.current === ctl) inflight.current = null;
    }
  }, []);

  useEffect(() => {
    live.current = active && trigger;
    if (!live.current) { setData(null); setError(null); return; }
    let id: ReturnType<typeof setInterval> | undefined;
    // debounce: a trigger that flips back on within 15 s of the last run waits out the rest
    const t = setTimeout(() => { run(); id = setInterval(run, POLL_MS); }, Math.max(0, POLL_MS - (Date.now() - lastRun.current)));
    return () => { clearTimeout(t); clearInterval(id); };
  }, [active, trigger, run]);

  useEffect(() => () => { inflight.current?.abort(); }, []);

  if (!active) return null;
  return (
    <aside className="panel-shell mt-2 p-2.5 md:p-3.5" aria-label="Forecast">
      <div className="flex items-center justify-between text-[7px] uppercase tracking-[0.11em] text-[#bca18e] md:text-[9px]">
        <span>Forecast - next 20 min</span>
        <button type="button" onClick={run} className="border border-[#2a201b] px-1.5 py-0.5 text-[#e68450] hover:bg-[#2a201b]">
          Run forecast
        </button>
      </div>
      {error && <div className="mt-1 text-[9px] text-[#ff7a6b] md:text-[11px]">{error}</div>}
      {data && (
        <>
          <ul aria-live="polite" className="mt-1 space-y-0.5 text-[9px] text-[#d9c4b4] md:text-[11px]">
            {data.lines.map((l) => (
              <li key={l} className={l.startsWith("Recommended:") ? "font-bold text-[#e68450]" : ""}>{l}</li>
            ))}
          </ul>
          <table className="mt-1.5 w-full text-left text-[8px] text-[#aa8f7f] md:text-[9px]">
            <thead><tr><th>Throttle</th><th>Breach</th><th>Range</th></tr></thead>
            <tbody>
              {data.options.map((o) => (
                <tr key={o.throttle}>
                  <td>{Math.round(o.throttle * 100)}%{o.is_current ? " (now)" : ""}</td>
                  <td>{o.breach ? `${o.breach.limit.toUpperCase()} in ${formatClock(o.breach.t_s)}` : "none"}</td>
                  <td>{o.range_km == null ? "-" : `${Math.round(o.range_km)} km`}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-1 text-[7px] uppercase tracking-[0.1em] text-[#aa8f7f] md:text-[8px]">Assumes {data.fuel_l} L on board</div>
        </>
      )}
    </aside>
  );
}
