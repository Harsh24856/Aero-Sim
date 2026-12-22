"use client";

import { useEffect, useMemo, useState } from "react";
import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import { ReadingGroups, Stat, type Readings } from "@/components/FlightPage";
import LineSeries, { SERIES } from "@/components/LineSeries";
import { flightHours, formatSimClock, isV4Family, type ModelVersion } from "@/lib/timeScale";
import { formatAirspeed, formatAirspeedSecondary, formatAltitude, formatAltitudeFeet } from "@/lib/units";
import { faultLabel } from "@/lib/v4";

/**
 * Replay of a recorded flight: one telemetry_logs row per simulated second.
 *
 * Health and RUL are null until the AI's 128 s window is full. They stay "--" and leave a
 * gap in the chart: as zeros they would draw a cliff at the start of every flight.
 */

export type ReplayRow = {
  time_offset_s: number;
  altitude: number | null;
  throttle: number | null;
  airspeed: number | null;
  aoa: number | null;
  engine_rpm: number | null;
  prop_rpm: number | null;
  power_kw: number | null;
  fuel_flow: number | null;
  thrust: number | null;
  lift: number | null;
  drag: number | null;
  egt: number | null;
  cht: number | null;
  oil_pressure: number | null;
  oil_temp: number | null;
  vibx: number | null;
  viby: number | null;
  vibz: number | null;
  fault_detected: boolean | null;
  detection_confidence: number | null;
  health_percent: number | null;
  rul_percent_remaining: number | null;
  rul_hours: number | null;
  // physics v4 (backend/dbv4.py) - absent on v2/v3 rows
  engine_hours?: number | null;
  coolant_temp?: number | null;
  manifold_pressure_kpa?: number | null;
  battery_voltage?: number | null;
  margin_min?: number | null;
  rul_calendar_hours?: number | null;
  rul_band_hours?: number | null;
  wear_limited?: boolean | null;
  fault_modes?: Record<string, { probability: number | null; present: boolean; severity: number | null }> | null;
  residuals?: Record<string, number | null> | null;
  truth?: { faults_present?: string[] | null; sensor_faults?: Record<string, string> | null;
            wear_condition?: number | null; rul_hours?: number | null } | null;
};

const SPEEDS = [1, 2, 4, 8];

function fmt(v: number | null | undefined, digits = 1, suffix = ""): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "--";
  return `${v.toFixed(digits)}${suffix}`;
}

export default function MissionReplay({ rows, modelVersion = "v2" }: { rows: ReplayRow[]; modelVersion?: ModelVersion }) {
  const v4 = isV4Family(modelVersion);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  const last = Math.max(rows.length - 1, 0);
  const at = Math.min(idx, last);
  const cur = rows[at];

  // One logged row is one simulated second.
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); return; }
    const timer = setTimeout(() => setIdx(at + 1), 1000 / speed);
    return () => clearTimeout(timer);
  }, [playing, speed, at, last]);

  const chart = useMemo(() => {
    const data = rows.map((r) => ({ t: r.time_offset_s, health: r.health_percent, rul: r.rul_percent_remaining }));
    return (
      <LineSeries className="h-full" data={data} x="t" unit="%" domain={[0, 100]}
        lines={[{ key: "health", name: v4 ? "Wear condition" : "Health", color: SERIES.blue }, { key: "rul", name: "Remaining life", color: SERIES.orange }]} />
    );
  }, [rows, v4]);

  if (rows.length === 0) {
    return <p className="card mt-10 p-6 text-on-surface-variant">No per-second telemetry was recorded for this flight.</p>;
  }

  const seek = (i: number) => { setIdx(i); setPlaying(false); };
  // Knots and feet beside the stored SI values: the units aircrew read.
  const groups: Readings = [
    { title: "Flight", items: [
      ["Altitude", formatAltitude(cur.altitude), formatAltitudeFeet(cur.altitude)],
      ["Airspeed", formatAirspeed(cur.airspeed), formatAirspeedSecondary(cur.airspeed)],
      ["Throttle", cur.throttle === null ? "--" : `${(cur.throttle * 100).toFixed(0)}%`],
      ["Angle of attack", fmt(cur.aoa, 1, "\u00b0")],
    ] },
    { title: "Powerplant", items: [
      ["Engine", fmt(cur.engine_rpm, 0, " rpm")],
      ["Propeller", fmt(cur.prop_rpm, 0, " rpm")],
      ["Power", fmt(cur.power_kw, 1, " kW")],
      ["Fuel flow", fmt(cur.fuel_flow, 2, v4 ? " L/h" : " kg/h")],
      ...(v4 ? [["Manifold", fmt(cur.manifold_pressure_kpa, 1, " kPa")] as [string, string]] : []),
    ] },
    { title: "Thermal and oil", items: [
      ["EGT", fmt(cur.egt, 0, " \u00b0C")],
      ["CHT", fmt(cur.cht, 0, " \u00b0C")],
      ["Oil pressure", v4 ? fmt(cur.oil_pressure, 2, " bar") : fmt(cur.oil_pressure, 1)],
      ["Oil temperature", fmt(cur.oil_temp, 0, " \u00b0C")],
      ...(v4 ? [["Coolant", fmt(cur.coolant_temp, 0, " \u00b0C")] as [string, string],
                ["Battery", fmt(cur.battery_voltage, 2, " V")] as [string, string]] : []),
    ] },
    { title: "Forces and vibration", items: [
      ["Thrust", fmt(cur.thrust, 0, " N")],
      ["Drag", fmt(cur.drag, 0, " N")],
      ["Vibration X", fmt(cur.vibx, 2, v4 ? " g" : "")],
      ["Vibration Y", fmt(cur.viby, 2, v4 ? " g" : "")],
      ["Vibration Z", fmt(cur.vibz, 2, v4 ? " g" : "")],
    ] },
  ];
  const named = Object.entries(cur.fault_modes ?? {}).filter(([, f]) => f.present);
  const injected = (cur.truth?.faults_present ?? []).map(faultLabel);
  const sensors = Object.entries(cur.truth?.sensor_faults ?? {}).map(([c, k]) => `${c} ${k}`);
  const clock = v4 ? `${formatSimClock(cur.time_offset_s)} of flight, ${fmt(cur.engine_hours, 1)} engine h`
    : modelVersion === "v3" ? `${formatSimClock(cur.time_offset_s)} simulated`
    : `${flightHours(cur.time_offset_s, modelVersion).toFixed(2)} h real`;

  return (
    <div className="mt-8">
      {/* Transport: stays in reach while the readings below change. */}
      <div className="sticky top-16 z-20 -mx-4 border-y border-outline-variant/50 bg-background/95 px-4 py-3 md:mx-0 md:rounded-xl md:border md:px-5">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div className="flex items-center gap-2">
            <button type="button" onClick={() => seek(0)} className="btn btn-ghost !px-3.5" aria-label="Restart"><SkipBack size={16} /></button>
            <button type="button" onClick={() => { if (at >= last) setIdx(0); setPlaying((p) => !p); }} className="btn btn-primary !px-3.5" aria-label={playing ? "Pause" : "Play"}>
              {playing ? <Pause size={16} /> : <Play size={16} />}
            </button>
            <button type="button" onClick={() => seek(last)} className="btn btn-ghost !px-3.5" aria-label="Jump to end"><SkipForward size={16} /></button>
          </div>
          <input type="range" min={0} max={last} value={at} onChange={(e) => seek(Number(e.target.value))}
            className="cockpit-range order-last w-full md:order-none md:w-auto md:flex-1" aria-label="Scrub mission time" aria-valuetext={clock} />
          <div role="group" aria-label="Playback speed" className="seg ml-auto">
            {SPEEDS.map((s) => (
              <button key={s} type="button" aria-pressed={speed === s} onClick={() => setSpeed(s)} className={speed === s ? "is-on" : ""}>{s}x</button>
            ))}
          </div>
        </div>
        <p className="mt-2 text-sm tabular-nums text-on-surface-variant"><span className="font-medium text-primary">{cur.time_offset_s.toFixed(0)} s</span> of {rows[last].time_offset_s.toFixed(0)} s <span className="ml-3">{clock}</span></p>
      </div>

      <div className="mt-6 grid gap-5 lg:grid-cols-[1fr_2fr]">
        <dl className="card grid content-start gap-6 p-6 sm:grid-cols-3 lg:grid-cols-1">
          <Stat big label={v4 ? "Wear condition" : "Health"} value={fmt(cur.health_percent, 1, "%")} />
          <Stat label="Remaining life" value={fmt(cur.rul_percent_remaining, 1, "%")}>
            {v4 && cur.rul_hours != null && (
              <>
                {cur.rul_hours.toFixed(0)}{cur.rul_band_hours != null && ` \u00b1${cur.rul_band_hours.toFixed(0)}`} h
                {cur.rul_calendar_hours != null && `, calendar ${cur.rul_calendar_hours.toFixed(0)} h`}{cur.wear_limited && ", limited by wear"}
              </>
            )}
          </Stat>
          <Stat label="Fault status" tone={cur.fault_detected ? "!text-[#ff9a72]" : cur.fault_detected === false ? "!text-[#93d293]" : ""}
            value={cur.fault_detected === null ? "--" : cur.fault_detected ? "Detected" : "Clear"}>
            {cur.detection_confidence !== null && `${(cur.detection_confidence * 100).toFixed(0)}% fault probability`}
          </Stat>
        </dl>
        <figure className="card flex flex-col p-6">
          <figcaption>
            <span className="h3">Health over the flight</span>
            <span className="mt-1 block text-sm text-on-surface-variant">
              {cur.health_percent === null ? "No AI output yet: it needs 128 seconds of flight before its first answer." : "The vertical line follows the playback."}
            </span>
          </figcaption>
          <div className="relative mt-3 h-72">
            {chart}
            {/* Its own element, so playback does not redraw the chart. Insets match the plot area. */}
            <div className="pointer-events-none absolute bottom-12 left-16 right-3 top-2" aria-hidden>
              <div className="h-full border-l border-primary/80" style={{ transform: `translateX(${last ? (at / last) * 100 : 0}%)` }} />
            </div>
          </div>
        </figure>
      </div>

      {v4 && (
        <section className="mt-12 grid gap-10 md:grid-cols-2">
          <div className="border-t border-outline-variant/60 pt-4">
            <h2 className="h3">What the AI named</h2>
            <div className="mt-3 space-y-1.5 text-lg">
              {named.length === 0 ? <p className="text-primary">{cur.fault_modes ? "No component fault" : "--"}</p> : named.map(([n, f]) => (
                <p key={n} className="flex justify-between gap-4 text-[#ff9a72]"><span>{faultLabel(n)}</span><span className="tabular-nums">{f.severity != null && `${(f.severity * 100).toFixed(0)}%`}</span></p>
              ))}
            </div>
            {cur.margin_min != null && <p className="mt-2 text-sm text-on-surface-variant">Operating margin {(cur.margin_min * 100).toFixed(0)}%</p>}
          </div>
          <div className="border-t border-outline-variant/60 pt-4">
            <h2 className="h3">What was injected</h2>
            <p className="mt-3 text-lg text-primary">{injected.length ? injected.join(", ") : "No engine fault"}</p>
            {sensors.length > 0 && <p className="mt-1 text-[#ffd27a]">Sensor: {sensors.join(", ")}</p>}
            {cur.truth?.wear_condition != null && (
              <p className="mt-2 text-sm text-on-surface-variant">
                True wear condition {(cur.truth.wear_condition * 100).toFixed(0)}%{cur.truth.rul_hours != null && `, true remaining life ${cur.truth.rul_hours.toFixed(0)} h`}
              </p>
            )}
          </div>
        </section>
      )}

      <section className="mt-12">
        <h2 className="h2 mb-6">Instruments</h2>
        <ReadingGroups groups={groups} />
      </section>
    </div>
  );
}
