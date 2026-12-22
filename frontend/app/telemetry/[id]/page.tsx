"use client";

import { useEffect, useMemo, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { ArrowRight, Play } from "lucide-react";
import FlightPage, { ReadingGroups, Stat, type Readings } from "@/components/FlightPage";
import LineSeries, { SERIES } from "@/components/LineSeries";
import { API } from "@/lib/api";
import { pct, rulOf } from "@/lib/runs";
import { supabase } from "@/lib/supabase";
import { isV4Family, modelVersionOf, tboHoursOf } from "@/lib/timeScale";
import { formatAirspeed, formatAirspeedSecondary, formatAltitude, formatAltitudeFeet, formatRul, isRulOutOfRange } from "@/lib/units";

type Simulation = {
  id: number;
  user_id: string;
  engine_model: string;
  started_at: string;
  ended_at: string | null;
  outcome: string | null;
  final_health_percent: number | null;
  final_rul_hours: number | null;
  final_telemetry: Record<string, unknown> | null;
  model_version: string | null;
  tbo_hours: number | null;
  mission?: string | null;
  groq_result: { status?: string; headline?: string; summary?: string; risk?: string } | null;
};

type LogRow = {
  time_offset_s: number;
  altitude: number | null;
  health_percent: number | null;
  rul_percent_remaining: number | null;
  egt: number | null;
  cht: number | null;
};

// Airspeed in knots and altitude with feet: the units a ground control station uses. The
// stored telemetry stays SI.
function readingsOf(t: Record<string, unknown>, v4: boolean): Readings {
  const num = (key: string) => (typeof t[key] === "number" ? (t[key] as number) : null);
  const f = (key: string, digits: number, unit = "") => { const v = num(key); return v == null ? "--" : `${v.toFixed(digits)}${unit}`; };
  const throttle = num("throttle");
  return [
    { title: "Flight", items: [
      ["Altitude", formatAltitude(num("altitude")), formatAltitudeFeet(num("altitude"))],
      ["Airspeed", formatAirspeed(num("airspeed")), formatAirspeedSecondary(num("airspeed"))],
      ["Throttle", throttle == null ? "--" : `${Math.round(throttle * 100)}%`],
      ["Angle of attack", f("aoa", 1, "°")],
    ] },
    { title: "Powerplant", items: [
      ["Engine", f("engine_rpm", 0, " rpm")], ["Propeller", f("prop_rpm", 0, " rpm")],
      ["Power", f("power_kw", 1, " kW")], ["Fuel flow", f("fuel_flow", 2, v4 ? " L/h" : " kg/h")],
    ] },
    { title: "Thermal and oil", items: [
      ["EGT", f("egt", 0, " °C")], ["CHT", f("cht", 0, " °C")],
      ["Oil temperature", f("oil_temp", 1, " °C")], ["Oil pressure", f("oil_pressure", 1, v4 ? " bar" : "")],
    ] },
    { title: "Vibration and wear", items: [
      ["Vibration X", f("vibx", 3, v4 ? " g" : "")], ["Vibration Y", f("viby", 3, v4 ? " g" : "")],
      ["Vibration Z", f("vibz", 3, v4 ? " g" : "")], ["Wear", f("wear", 4)],
    ] },
  ];
}

export default function TelemetryDetailPage() {
  const router = useRouter();
  const { id } = useParams<{ id: string }>();

  const [loading, setLoading] = useState(true);
  const [sim, setSim] = useState<Simulation | null>(null);
  const [logs, setLogs] = useState<LogRow[]>([]);
  const [resuming, setResuming] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data: { session } } = await supabase.auth.getSession();
      if (!session) { router.push("/login"); return; }
      // RLS returns nothing for another user's run, so "not yours" and "does not exist"
      // look the same here.
      const [{ data }, { data: rows }] = await Promise.all([
        supabase.from("simulations")
          .select("id, user_id, engine_model, started_at, ended_at, outcome, final_health_percent, final_rul_hours, final_telemetry, groq_result, model_version, tbo_hours, mission")
          .eq("id", id).single(),
        supabase.from("telemetry_logs")
          .select("time_offset_s, altitude, health_percent, rul_percent_remaining, egt, cht")
          .eq("simulation_id", id).order("time_offset_s", { ascending: true }),
      ]);
      if (cancelled) return;
      setSim(data);
      setLogs(rows ?? []);
      setLoading(false);
    })();
    return () => { cancelled = true; };
  }, [id, router]);

  const handleContinue = async () => {
    if (!sim) return;
    setResuming(true);
    setResumeError(null);
    try {
      const { data: sessionData } = await supabase.auth.getSession();
      const userId = sessionData.session?.user?.id;
      if (!userId) {
        router.push("/login");
        return;
      }
      const res = await fetch(`${API}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ simulation_id: sim.id, user_id: userId }),
      });
      const result = await res.json();
      if (result.status !== "ok") {
        setResumeError(result.message || "Could not resume this simulation.");
        setResuming(false);
        return;
      }
      // resumed=1: /resume has already restored the physics twin, so the cockpit must adopt
      // its altitude, throttle and airspeed instead of flying a fresh take-off over them.
      router.push(`/simulate?engine=${result.engine_model}&resumed=1`);
    } catch {
      setResumeError("Could not reach the backend. Check that it is running.");
      setResuming(false);
    }
  };

  const { chart, aiData, aiGaps } = useMemo(() => {
    const chart = logs.map((l) => ({
      t: Math.round(l.time_offset_s),
      altitude: l.altitude ?? undefined,
      egt: l.egt ?? undefined,
      cht: l.cht ?? undefined,
      health: l.health_percent ?? undefined,
      rul: l.rul_percent_remaining ?? undefined,
    }));
    // The AI answers only once its 128 s window is full, so its chart starts at the first
    // answer. A later gap (a resume restarts the window) is shaded and labelled.
    const first = chart.findIndex((d) => d.health !== undefined);
    const aiData = first < 0 ? [] : chart.slice(first);
    const aiGaps: { x1: number; x2: number; label: string }[] = [];
    aiData.forEach((d, i) => {
      if (d.health !== undefined) return;
      const prev = aiData[i - 1];
      const open = aiGaps[aiGaps.length - 1];
      const next = aiData[i + 1] ?? d;
      if (prev?.health === undefined && open) open.x2 = next.t;
      else aiGaps.push({ x1: prev ? prev.t : d.t, x2: next.t, label: "AI refilling after resume" });
    });
    return { chart, aiData, aiGaps };
  }, [logs]);

  const analysis = sim?.groq_result?.status === "ok" ? sim.groq_result : null;

  return (
    <FlightPage back={{ href: "/telemetry", label: "Back to history" }} sim={sim} loading={loading}
      actions={sim && (
        <div className="flex flex-col gap-2 sm:items-end">
          <div className="flex flex-wrap gap-3">
            <Link href={`/mission/replay/${sim.id}`} className="btn btn-ghost">Replay</Link>
            <button type="button" onClick={handleContinue} disabled={resuming || !sim.final_telemetry} className="btn btn-primary">
              <Play size={15} aria-hidden className="fill-current" /> {resuming ? "Resuming..." : "Continue flight"}
            </button>
          </div>
          {!sim.final_telemetry && <p className="text-sm text-on-surface-variant">No saved state to continue from.</p>}
          {resumeError && <p role="alert" className="text-sm text-[#ff9a72]">{resumeError}</p>}
        </div>
      )}>
      {sim && (
        <>
          <section className={`card mt-10 grid gap-8 p-6 md:p-8 ${analysis ? "lg:grid-cols-[auto_1fr] lg:gap-14" : ""}`}>
            <dl className="flex flex-wrap gap-x-12 gap-y-6 lg:flex-col">
              <Stat big label="Final health" value={pct(sim.final_health_percent)} />
              <Stat label="Remaining life" value={pct(rulOf(sim))}>
                {sim.final_rul_hours != null && (
                  <>{formatRul(sim.final_rul_hours, modelVersionOf(sim))}{isRulOutOfRange(sim.final_rul_hours, modelVersionOf(sim), tboHoursOf(sim)) && ", extrapolated"}</>
                )}
              </Stat>
            </dl>
            {analysis && (
              <div>
                <h2 className="h3">Post-flight analysis {analysis.risk && <span className="chip ml-2 align-middle">{analysis.risk} risk</span>}</h2>
                {/* Plain text: third-party model output. */}
                <p className="mt-4 max-w-[56ch] text-xl leading-snug text-primary">{analysis.headline}</p>
                <p className="mt-3 max-w-[65ch] leading-relaxed text-on-surface-variant">{analysis.summary}</p>
              </div>
            )}
          </section>
          <Link href={`/mission/report/${sim.id}`} className="link mt-4 py-2">Full report <ArrowRight size={16} aria-hidden /></Link>

          {chart.length > 1 && (
            <section className="mt-10">
              <h2 className="h2">Flight profile</h2>
              <div className="mt-6 grid gap-5 lg:grid-cols-2">
                <figure className="card p-5">
                  <figcaption className="h3 mb-3">Altitude</figcaption>
                  <LineSeries data={chart} x="t" unit=" m" syncId="flight" lines={[{ key: "altitude", name: "Altitude", color: SERIES.blue }]} />
                </figure>
                <figure className="card p-5">
                  <figcaption className="h3 mb-3">Temperatures</figcaption>
                  <LineSeries data={chart} x="t" unit="°" syncId="flight"
                    lines={[{ key: "egt", name: "Exhaust gas (EGT)", color: SERIES.orange }, { key: "cht", name: "Cylinder head (CHT)", color: SERIES.blue }]} />
                </figure>
                <figure className="card p-5 lg:col-span-2">
                  <figcaption>
                    <span className="h3">Engine health from the AI</span>
                    <span className="mt-1 block text-sm text-on-surface-variant">The AI answers once it has 128 seconds of flight.</span>
                  </figcaption>
                  {aiData.length === 0
                    ? <p className="py-12 text-center text-on-surface-variant">This flight ended before the AI&rsquo;s first answer.</p>
                    : <LineSeries className="mt-3 h-64" data={aiData} x="t" unit="%" domain={[0, 100]} gaps={aiGaps} syncId="flight"
                        lines={[{ key: "health", name: "Health", color: SERIES.blue }, { key: "rul", name: "Remaining life", color: SERIES.orange }]} />}
                </figure>
              </div>
            </section>
          )}

          {sim.final_telemetry && (
            <section className="mt-14">
              <h2 className="h2 mb-6">Final instrument readings</h2>
              <ReadingGroups groups={readingsOf(sim.final_telemetry, isV4Family(sim.model_version))} />
            </section>
          )}
        </>
      )}
    </FlightPage>
  );
}
