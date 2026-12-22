"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import Navbar from "@/components/Navbar";
import RunList, { RunListSkeleton } from "@/components/RunList";
import { RUN_COLUMNS, average, pct, rulOf, toRuns, type Run } from "@/lib/runs";
import { supabase } from "@/lib/supabase";

const PAGE = 25;

export default function TelemetryListPage() {
  const router = useRouter();
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [total, setTotal] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);

  // RLS already scopes this to the signed-in user's own rows.
  const fetchPage = useCallback((from: number) => supabase
    .from("simulations")
    .select(RUN_COLUMNS, { count: "exact" })
    .order("started_at", { ascending: false })
    .range(from, from + PAGE - 1), []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data: { session } } = await supabase.auth.getSession();
      if (!session) { router.push("/login"); return; }
      const { data, count, error } = await fetchPage(0);
      if (cancelled) return;
      setError(!!error);
      setRuns(toRuns(data));
      setTotal(count ?? data?.length ?? 0);
    })();
    const { data: listener } = supabase.auth.onAuthStateChange((_event, session) => {
      if (!session) router.push("/login");
    });
    return () => { cancelled = true; listener.subscription.unsubscribe(); };
  }, [router, fetchPage]);

  const loadMore = async () => {
    setBusy(true);
    const { data, error } = await fetchPage(runs!.length);
    setError(!!error);
    // A flight recorded meanwhile shifts the pages by one: keep each run once.
    setRuns((have) => [...have!, ...toRuns(data).filter((r) => !have!.some((h) => h.id === r.id))]);
    setBusy(false);
  };

  const ruls = (runs ?? []).map(rulOf).filter((v): v is number => v != null);
  const scope = runs && runs.length < total ? `latest ${runs.length}` : "all flights";

  return (
    <>
      <Navbar />
      <main id="main" className="wrap flex-1 pb-20 pt-24 md:pt-28">
        <h1 className="h1">Telemetry history</h1>
        <p className="lead">Every flight you have recorded. Open one for its sensors, charts and report, or to continue flying it.</p>

        {runs && runs.length > 0 && (
          <dl className="mt-8 flex flex-wrap gap-x-14 gap-y-5">
            <div><dt className="text-sm text-on-surface-variant">Flights</dt><dd className="num mt-1 text-4xl">{total}</dd></div>
            <div><dt className="text-sm text-on-surface-variant">Average final health, {scope}</dt><dd className="num mt-1 text-4xl">{pct(average(runs.map((r) => r.final_health_percent)))}</dd></div>
            <div><dt className="text-sm text-on-surface-variant">Best remaining life, {scope}</dt><dd className="num mt-1 text-4xl">{ruls.length ? pct(Math.min(100, Math.max(...ruls))) : "--"}</dd></div>
          </dl>
        )}

        <div className="mt-8">
          {runs === null ? <RunListSkeleton rows={8} /> : runs.length > 0 ? (
            <>
              <RunList runs={runs} />
              {runs.length < total && (
                <button type="button" onClick={loadMore} disabled={busy} className="btn btn-ghost mt-5">
                  {busy ? "Loading..." : `Load more (${total - runs.length} left)`}
                </button>
              )}
            </>
          ) : !error && (
            <div className="card px-6 py-14 text-center">
              <h2 className="h3">No flights yet</h2>
              <p className="mx-auto mt-2 max-w-md text-on-surface-variant">Fly an engine and its health, sensors and replay are kept here.</p>
              <Link href="/engine" className="btn btn-primary mt-6">Pick an engine</Link>
            </div>
          )}
          {error && <p role="alert" className="mt-5 text-[#ff9a72]">Could not load your flights. Check the connection and reload the page.</p>}
        </div>
      </main>
    </>
  );
}
