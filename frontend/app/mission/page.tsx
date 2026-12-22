"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { Play } from "lucide-react";
import Backdrop from "@/components/Backdrop";
import Navbar from "@/components/Navbar";
import RunList, { RunListSkeleton } from "@/components/RunList";
import { API } from "@/lib/api";
import { ENGINES, type EngineId } from "@/lib/engines";
import { MISSION_PRESETS, eventsFor, presetDuration, presetEngineHours, type MissionEnv, type MissionPreset } from "@/lib/missionPresets";
import { RUN_COLUMNS, toRuns, type Run } from "@/lib/runs";
import { supabase } from "@/lib/supabase";
import { ENGINE_INPUTS } from "@/lib/telemetry";
import { formatSimClock } from "@/lib/timeScale";

/** The mission's inputs in the cockpit's own units: "ISA Dev +28 °C", "Humidity 70%". */
function conditions(env: MissionEnv | undefined): string[] {
  const list = ENGINE_INPUTS
    .filter((f) => typeof env?.[f.key as keyof MissionEnv] === "number")
    .map((f) => `${f.label} ${f.show(env![f.key as keyof MissionEnv] as number)}`);
  if (env?.oil_thermostat_open === false) list.push("Oil thermostat stuck");
  return list.length ? list : ["standard day"];
}

export default function MissionPage() {
  const router = useRouter();
  const [preset, setPreset] = useState<MissionPreset>(MISSION_PRESETS[0]);
  const [engine, setEngine] = useState<EngineId>("Rotax_914_ULF");
  const [runs, setRuns] = useState<Run[] | null>(null);
  // Engine hours per flight hour, from the backend; null when it is not running v4 or v5.
  const [lifeScale, setLifeScale] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data: { session } } = await supabase.auth.getSession();
      if (!session) { router.push("/login"); return; }
      // RLS scopes this to the signed-in user.
      const { data } = await supabase.from("simulations").select(RUN_COLUMNS).order("started_at", { ascending: false }).limit(6);
      if (!cancelled) setRuns(toRuns(data));
    })();
    fetch(`${API}/scenarios`).then((r) => r.json())
      .then((r) => { if (!cancelled && r?.status === "ok") setLifeScale(r.life_scale ?? null); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [router]);

  const engineShort = ENGINES.find((e) => e.id === engine)!.short;
  const applies = eventsFor(preset, engine);
  const skipped = (preset.events ?? []).filter((e) => !applies.includes(e));

  return (
    <>
      <Navbar />
      <main id="main" className="relative flex-1 pb-20 pt-24 md:pt-28">
        <Backdrop kind="dither" className="!bottom-auto h-72" />
        <div className="wrap relative">
          <h1 className="h1">Missions</h1>
          <p className="lead">
            Each sortie sets the weather, flies scripted legs and injects faults on the mission clock, so you can watch the twin and the AI respond.
          </p>

          <div className="mt-10 grid gap-5 lg:grid-cols-12">
            <div role="group" aria-label="Sorties" className="grid content-start gap-2 sm:grid-cols-2 lg:col-span-4 lg:grid-cols-1">
              {MISSION_PRESETS.map((p) => {
                const on = p.id === preset.id;
                return (
                  <button key={p.id} type="button" aria-pressed={on} onClick={() => setPreset(p)}
                    className={`card card-link p-4 text-left ${on ? "!border-tertiary !bg-surface-container-high" : ""}`}>
                    <span className="h3 block">{p.name}</span>
                    <span className="mt-1 block text-sm text-on-surface-variant">{p.tagline}</span>
                  </button>
                );
              })}
            </div>

            <section key={preset.id} aria-label={preset.name} className="card enter p-5 md:p-7 lg:col-span-8">
              <h2 className="h2">{preset.name}</h2>
              <p className="mt-3 max-w-[65ch] leading-relaxed text-on-surface-variant">{preset.description}</p>

              <AltitudeProfile preset={preset} />

              <div className="mt-6 grid gap-x-10 gap-y-6 md:grid-cols-2">
                <div>
                  <h3 className="h3">Legs</h3>
                  <ol className="mt-3 space-y-2.5 text-sm">
                    {preset.legs.map((l, i) => (
                      <li key={i}>
                        <span className="flex justify-between gap-4 text-primary"><span>{l.label}</span><span className="tabular-nums">{formatSimClock(l.seconds)}</span></span>
                        <span className="tabular-nums text-on-surface-variant">
                          {Math.round(l.altitude).toLocaleString()} m, {Math.round(l.throttle * 100)}% throttle, {Math.round(l.airspeed * 1.943844)} kt
                        </span>
                      </li>
                    ))}
                  </ol>
                </div>
                <div className="space-y-6 text-sm">
                  <div>
                    <h3 className="h3">Conditions</h3>
                    <p className="mt-2 text-on-surface-variant">
                      {preset.scenario === "healthy" ? "Healthy engine at 300 h" : preset.scenario.replace(/_/g, " ")}, {conditions(preset.env).join(", ")}
                    </p>
                  </div>
                  {(preset.events?.length ?? 0) > 0 && (
                    <div>
                      <h3 className="h3">Faults on the clock</h3>
                      <ul className="mt-2 space-y-1.5">
                        {preset.events!.map((e) => {
                          const off = skipped.includes(e);
                          return (
                            <li key={`${e.at}:${e.label}`} className={off ? "text-on-surface-variant" : "text-primary"}>
                              <span className="mr-3 tabular-nums text-tertiary">{formatSimClock(e.at)}</span>{e.label}
                              {off && ` (not on a ${engineShort}, it has no such hardware)`}
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  )}
                  <div>
                    <h3 className="h3">Watch for</h3>
                    <p className="mt-2 leading-relaxed text-on-surface-variant">{preset.watchFor}</p>
                  </div>
                </div>
              </div>

              <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-outline-variant/50 pt-6">
                <div role="group" aria-label="Engine" className="seg">
                  {ENGINES.map((e) => (
                    <button key={e.id} type="button" aria-pressed={engine === e.id} onClick={() => setEngine(e.id)} className={engine === e.id ? "is-on" : ""}>{e.short}</button>
                  ))}
                </div>
                <div className="flex flex-wrap items-center gap-4">
                  <span className="text-sm tabular-nums text-on-surface-variant">
                    {formatSimClock(presetDuration(preset))} flight{lifeScale != null && `, +${Math.round(presetEngineHours(preset, lifeScale))} engine h`}
                  </span>
                  <button type="button" className="btn btn-primary"
                    onClick={() => router.push(`/simulate?engine=${encodeURIComponent(engine)}&preset=${encodeURIComponent(preset.id)}`)}>
                    <Play size={15} className="fill-current" aria-hidden /> Launch
                  </button>
                </div>
              </div>
            </section>
          </div>
          <p className="mt-4 max-w-[80ch] text-sm leading-relaxed text-on-surface-variant">
            The mission clock starts once the AI has its first 128 seconds of flight. Flight time is real time; engine hours run {lifeScale != null ? `${lifeScale} times` : ""} faster, so a sortie visibly ages the engine.
          </p>

          <section className="mt-16">
            <div className="mb-5 flex items-end justify-between gap-4">
              <h2 className="h2">Recent flights</h2>
              <Link href="/telemetry" className="link py-2">View all</Link>
            </div>
            {runs === null ? <RunListSkeleton /> : runs.length > 0 ? <RunList runs={runs} /> : (
              <p className="card px-6 py-12 text-center text-on-surface-variant">No flights yet. Launch a sortie and its replay and report appear here.</p>
            )}
          </section>
        </div>
      </main>
    </>
  );
}

/** Altitude over the sortie, drawn from its legs, with a mark where each fault starts. */
function AltitudeProfile({ preset }: { preset: MissionPreset }) {
  const total = presetDuration(preset);
  const top = Math.max(...preset.legs.map((l) => l.altitude)) * 1.15;
  const y = (alt: number) => 100 - (alt / top) * 100;
  // The aircraft reaches a leg's altitude early in the leg and holds it.
  let t = 0;
  const line = ["0,100"];
  for (const l of preset.legs) {
    line.push(`${((t + l.seconds * 0.45) / total) * 100},${y(l.altitude)}`, `${((t + l.seconds) / total) * 100},${y(l.altitude)}`);
    t += l.seconds;
  }
  const peak = Math.max(...preset.legs.map((l) => l.altitude));
  return (
    <figure className="mt-6">
      <div className="relative h-32">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-full w-full" role="img" aria-label={`Altitude profile, up to ${peak.toLocaleString()} metres`}>
          <polygon points={`${line.join(" ")} 100,100`} fill="var(--color-tertiary)" fillOpacity="0.12" />
          <polyline points={line.join(" ")} fill="none" stroke="var(--color-tertiary)" strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
        </svg>
        {preset.events?.map((e) => (
          <span key={`${e.at}:${e.label}`} title={e.label} className="absolute inset-y-0 border-l border-dashed border-primary/60" style={{ left: `${(e.at / total) * 100}%` }} />
        ))}
      </div>
      <figcaption className="mt-2 flex justify-between text-sm tabular-nums text-on-surface-variant">
        <span>Planned altitude, up to {peak.toLocaleString()} m</span>
        {(preset.events?.length ?? 0) > 0 && <span>Dashed lines mark faults</span>}
      </figcaption>
    </figure>
  );
}
