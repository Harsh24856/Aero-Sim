"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, LogOut } from "lucide-react";
import Backdrop from "@/components/Backdrop";
import EnginesCard from "@/components/EnginesCard";
import LineSeries, { SERIES } from "@/components/LineSeries";
import Navbar from "@/components/Navbar";
import RunList, { RunListSkeleton } from "@/components/RunList";
import { engineName } from "@/lib/engines";
import { RUN_COLUMNS, average, elapsedOf, pct, rulOf, toRuns, type Run } from "@/lib/runs";
import { supabase } from "@/lib/supabase";
import { engineHoursOf, flightHours, modelVersionOf, usesEngineHours } from "@/lib/timeScale";

const TREND_RUNS = 30;

/** v3 and later count engine hours (wear x TBO); legacy v2 runs their real-world equivalent. */
function hoursOf(r: Run): number {
  if (usesEngineHours(modelVersionOf(r))) return engineHoursOf(r) ?? 0;
  const secs = elapsedOf(r);
  return secs != null ? flightHours(secs, "v2") : 0;
}

export default function DashboardPage() {
  const router = useRouter();
  const [userName, setUserName] = useState("");
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [total, setTotal] = useState(0);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data } = await supabase.auth.getSession();
      const user = data.session?.user;
      if (!user) { router.push("/login"); return; }
      const [{ data: profile }, { data: rows, count }] = await Promise.all([
        supabase.from("profiles").select("name").eq("id", user.id).single(),
        // RLS scopes this to the signed-in user's own runs.
        supabase.from("simulations").select(RUN_COLUMNS, { count: "exact" })
          .order("started_at", { ascending: false }).limit(TREND_RUNS),
      ]);
      if (cancelled) return;
      setUserName(profile?.name || user.user_metadata?.name || user.email || "Pilot");
      setRuns(toRuns(rows));
      setTotal(count ?? rows?.length ?? 0);
    })();
    const { data: listener } = supabase.auth.onAuthStateChange((_event, session) => {
      if (!session) router.push("/login");
    });
    return () => { cancelled = true; listener.subscription.unsubscribe(); };
  }, [router]);

  const { stats, trend, usage } = useMemo(() => {
    const list = runs ?? [];
    const counts = new Map<string, number>();
    for (const r of list) counts.set(r.engine_model, (counts.get(r.engine_model) ?? 0) + 1);
    return {
      stats: {
        health: average(list.map((r) => r.final_health_percent)),
        rul: average(list.map(rulOf)),
        hours: list.reduce((sum, r) => sum + hoursOf(r), 0),
      },
      // Oldest first for the trend; the list below stays newest first.
      trend: list.filter((r) => r.final_health_percent != null).reverse().map((r, i) => ({
        run: i + 1, health: r.final_health_percent, rul: rulOf(r), date: new Date(r.started_at).toLocaleDateString(),
      })),
      usage: [...counts].sort((a, b) => b[1] - a[1]),
    };
  }, [runs]);

  const signOut = async () => {
    await supabase.auth.signOut();
    router.push("/home");
  };

  const scope = runs && runs.length < total ? `last ${runs.length} flights` : "all flights";

  return (
    <>
      <Navbar />
      <main id="main" className="relative flex-1 pb-20 pt-24 md:pt-28">
        <Backdrop kind="dither" className="!bottom-auto h-80" />
        <div className="wrap relative">
          <header className="flex flex-wrap items-end justify-between gap-6">
            <h1 className="h1 min-w-0 break-words">{userName ? `Welcome back, ${userName}` : "Dashboard"}</h1>
            <Link href="/engine" className="btn btn-primary">New flight <ArrowRight size={16} aria-hidden /></Link>
          </header>

          {runs === null ? (
            <div className="mt-10 grid gap-4 lg:grid-cols-[1fr_2fr]"><div className="skel h-72" /><div className="skel h-72" /></div>
          ) : runs.length > 0 && (
            <div className="mt-10 grid gap-5 lg:grid-cols-[1fr_2fr]">
              <dl className="card grid grid-cols-2 gap-6 p-6 lg:grid-cols-1 lg:content-between">
                <div><dt className="text-sm text-on-surface-variant">Average health, {scope}</dt><dd className="num mt-1 text-6xl text-tertiary">{pct(stats.health)}</dd></div>
                <div><dt className="text-sm text-on-surface-variant">Average remaining life</dt><dd className="num mt-1 text-3xl">{pct(stats.rul)}</dd></div>
                <div><dt className="text-sm text-on-surface-variant">Flights recorded</dt><dd className="num mt-1 text-3xl">{total}</dd></div>
                <div><dt className="text-sm text-on-surface-variant" title="v3 and later: engine hours on the engine. Legacy runs: real-world equivalent flight time.">Engine hours, {scope}</dt><dd className="num mt-1 text-3xl">{stats.hours.toFixed(1)} h</dd></div>
              </dl>

              <section className="card flex flex-col p-6">
                <h2 className="h3">Health and remaining life by flight</h2>
                {trend.length > 1 ? (
                  <LineSeries className="mt-4 h-64" data={trend} x="run" unit="%" domain={[0, 100]} xLabel={(v) => `${v}`}
                    tipLabel={(row) => row?.date as string | undefined}
                    lines={[{ key: "health", name: "Health", color: SERIES.blue }, { key: "rul", name: "Remaining life", color: SERIES.orange, bridge: true }]} />
                ) : <p className="mt-4 text-on-surface-variant">The trend appears after your second diagnosed flight.</p>}
                {/* Runs by engine: four rows at most, so plain bars. */}
                <h3 className="mt-6 text-sm text-on-surface-variant">Flights by engine, {scope}</h3>
                <ul className="mt-3 grid gap-2 text-sm">
                  {usage.map(([id, n]) => (
                    <li key={id} className="grid grid-cols-[7.5rem_1fr] items-center gap-3">
                      <span className="text-primary">{engineName(id)}</span>
                      <span className="flex items-center gap-2 tabular-nums text-on-surface-variant">
                        <span className="h-2.5 rounded-r" style={{ width: `${(n / usage[0][1]) * 85}%`, background: SERIES.orange }} aria-hidden />{n}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            </div>
          )}

          <EnginesCard />

          <section className="mt-14">
            <div className="mb-5 flex items-end justify-between gap-4">
              <h2 className="h2">Recent flights</h2>
              <Link href="/telemetry" className="link py-2">View all</Link>
            </div>
            {runs === null ? <RunListSkeleton /> : runs.length > 0 ? <RunList runs={runs.slice(0, 8)} /> : (
              <div className="card px-6 py-14 text-center">
                <h3 className="h3">No flights yet</h3>
                <p className="mx-auto mt-2 max-w-md text-on-surface-variant">Your health trend, engine hours and recent flights fill in after the first one.</p>
              </div>
            )}
          </section>

          <div className="mt-14 flex justify-end">
            <button type="button" onClick={signOut} className="btn btn-ghost"><LogOut size={16} aria-hidden /> Sign out</button>
          </div>
        </div>
      </main>
    </>
  );
}
