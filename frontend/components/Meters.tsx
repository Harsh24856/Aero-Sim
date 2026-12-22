"use client";

import { memo, useState } from "react";
import { ArrowLeftRight, Pause, Play } from "lucide-react";
import { InputBar, SlidingBar } from "@/components/SlidingBar";
import { ENGINE_INPUTS, type RawTelemetry } from "@/lib/telemetry";

export type MetersProps = {
  /** Live airspeed in KNOTS for the semicircle gauge */
  speedKnots?: number;
  /** Live altitude in meters */
  altitude?: number;
  /** Throttle 0–100 */
  throttle: number;
  onThrottleChange: (v: number) => void;
  /** Speed target in whole knots */
  targetKnots: number;
  onTargetKnotsChange: (kt: number) => void;
  started: boolean;
  onStart: () => void;
  paused: boolean;
  onTogglePause: () => void;
  isSignedIn?: boolean | null;   // null = auth check still in flight
  /** The aircraft is on the CAN bus and owns the set-points: sliders lock, gauges show its values */
  canLive?: boolean;
  /** v4 only: the engine's current inputs, shown as the "Inputs to the engine" controls */
  engineInputs?: RawTelemetry | null;
  onEngineInputChange?: (key: keyof RawTelemetry, value: number | boolean) => void;
};

const TICK_COUNT = 52;
const MAX_SPEED = 135; // kt (= 250 km/h, the airframe ceiling in Simulator.tsx)
const MIN_SPEED = 68;  // kt (= 126 km/h / 35 m/s, the enforced stall floor)

// The 180 degree dome in a 300 x 150 box, one SVG path segment per tick.
const TICKS = Array.from({ length: TICK_COUNT }, (_, i) => {
  const angle = Math.PI - (i / (TICK_COUNT - 1)) * Math.PI;
  const at = (r: number) => `${(150 + r * Math.cos(angle)).toFixed(1)},${(135 - r * Math.sin(angle)).toFixed(1)}`;
  return `M${at(98)}L${at(118)}`;
});

// ─── Component ──────────────────────────────────────────────────────────────
function Meters({
  speedKnots = 0,
  altitude = 0,
  throttle,
  onThrottleChange,
  targetKnots,
  onTargetKnotsChange,
  started,
  onStart,
  paused,
  onTogglePause,
  isSignedIn = true,
  canLive = false,
  engineInputs,
  onEngineInputChange,
}: MetersProps) {
  const lit = 1 + Math.floor(Math.max(0, Math.min(1, speedKnots / MAX_SPEED)) * (TICK_COUNT - 1));
  // v4: the panel slides between the flight controls and the engine's other inputs.
  const [view, setView] = useState<"flight" | "engine">("flight");
  const hasInputs = !!(engineInputs && onEngineInputChange);
  const showEngine = view === "engine" && hasInputs;

  return (
    <section className="panel-shell relative flex h-full min-h-0 flex-col justify-between overflow-hidden p-3 md:p-4 bg-[#080808]">
      {/* Background ambient glow */}
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_60%_80%_at_50%_35%,rgba(232,118,58,0.12),transparent_70%)]" />

      {hasInputs && (
        <button
          type="button"
          onClick={() => setView(showEngine ? "flight" : "engine")}
          className="absolute right-2 top-2 z-20 flex items-center gap-1 rounded-sm border border-[#4c3025] bg-[#1a110d] min-h-8 px-2.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#d9c0ae] hover:text-[#ff8050]"
          aria-pressed={showEngine}
        >
          <ArrowLeftRight size={11} /> {showEngine ? "Flight controls" : "Engine inputs"}
        </button>
      )}

      {/* Two panes side by side in a 200%-wide strip; the swap slides it by half. */}
      <div className="relative z-10 min-h-0 flex-1 overflow-hidden">
      <div
        className="flex h-full w-[200%] transition-transform duration-300 ease-out motion-reduce:transition-none"
        style={{ transform: showEngine ? "translateX(-50%)" : "translateX(0)" }}
      >
      <div className="flex h-full w-1/2 min-h-0 flex-col justify-between" inert={showEngine} aria-hidden={showEngine}>
      {/* ── Top section: Throttle Stat | Semicircle Speedometer | Altitude Stat ── */}
      <div className="relative z-10 flex min-h-0 flex-1 items-center justify-between px-2 md:px-4">
        {/* Left: Throttle Stat */}
        <div className="flex flex-col items-start min-w-[70px]">
          <span className="text-2xl font-bold tracking-tight tabular-nums text-white md:text-3xl">
            {Math.round(throttle)}%
          </span>
          <span className="mt-0.5 text-[12px] font-medium uppercase tracking-wider text-[#9b8577]">
            Throttle
          </span>
        </div>

        {/* Center: Semicircle Arch Speedometer Gauge */}
        <div className="relative flex h-full max-h-[170px] w-full max-w-[280px] md:max-w-[320px] items-center justify-center">
          <svg viewBox="0 0 300 150" className="h-full w-full overflow-visible">
            <path d={TICKS.join("")} stroke="rgba(255, 255, 255, 0.18)" strokeWidth={2} strokeLinecap="round" />
            {/* The glow is a wide faint stroke: an SVG blur per tick cost more than the rest of the panel. */}
            <path d={TICKS.slice(0, lit).join("")} stroke="#e8763a" strokeOpacity={0.22} strokeWidth={7} strokeLinecap="round" />
            <path d={TICKS.slice(0, lit).join("")} stroke="#e8763a" strokeWidth={2.5} strokeLinecap="round" />
          </svg>

          {/* Speed number & unit in the center arch */}
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-end pb-3 md:pb-4">
            <span className="text-4xl font-bold leading-none tracking-tight tabular-nums text-white drop-shadow-[0_0_25px_rgba(255,255,255,0.25)] md:text-5xl">
              {Math.round(speedKnots)}
            </span>
            <span className="mt-1 text-[12px] font-semibold uppercase tracking-[0.2em] text-[#9b8577]">
              KT
            </span>
          </div>
        </div>

        {/* Right: Altitude Stat */}
        <div className="flex flex-col items-end min-w-[70px]">
          <span className="text-2xl font-bold tracking-tight tabular-nums text-white md:text-3xl">
            {Math.round(altitude).toLocaleString()}
          </span>
          <span className="mt-0.5 text-[12px] font-medium uppercase tracking-wider text-[#9b8577]">
            Alt (m)
          </span>
        </div>
      </div>

      {canLive && (
        <div role="status" className="relative z-10 mt-1 border border-[#2f4a30] bg-[#0d150e] px-2 py-1 text-center text-[12px] uppercase tracking-[0.12em] text-[#a8e0a8]">
          Aircraft on CAN bus: throttle and speed come from the aircraft
        </div>
      )}

      {/* ── Middle section: Throttle & Speed Target sliders side by side ── */}
      {/* The speed track starts at the stall floor, not at zero, so its end labels are
          spelled out; without them a near-empty bar reads as a fault. */}
      <div className="relative z-10 my-2 grid grid-cols-2 gap-4 md:gap-6">
        <SlidingBar label="Throttle" value={throttle} onChange={onThrottleChange} disabled={canLive}
          format={(v) => `${Math.round(v)}%`} />
        <SlidingBar label="Speed Target" min={MIN_SPEED} max={MAX_SPEED} disabled={canLive}
          value={targetKnots} onChange={onTargetKnotsChange}
          format={(v) => `${Math.round(v)} KT`} />
      </div>

      </div>

      {/* ── v4: atmosphere, fuel and installation inputs ── */}
      <div className={`flex h-full w-1/2 min-h-0 flex-col ${canLive ? "opacity-60" : ""}`} inert={!showEngine} aria-hidden={!showEngine}>
        {engineInputs && onEngineInputChange && (
          <>
            <div className="px-1 pb-2 pt-0.5 text-[12px] font-semibold uppercase tracking-[0.12em] text-[#d9c0ae]">
              Inputs to the engine
            </div>
            {/* px-2 / pt-3: room for the thumb at either end and the drag tooltip above it. */}
            <div className="grid min-h-0 flex-1 grid-cols-2 content-start gap-x-4 gap-y-2 overflow-y-auto px-2 pt-3 md:grid-cols-3">
              {ENGINE_INPUTS.map(({ key, label, min, max, step, show }) => (
                <InputBar key={key} label={label} min={min} max={max} step={step} format={show}
                  value={Number(engineInputs[key] ?? min)} disabled={canLive}
                  onChange={(v) => onEngineInputChange(key, Number(v.toFixed(4)))} />
              ))}
              <label className="flex items-center gap-1.5 text-[11px] uppercase tracking-[0.1em] text-[#d9c0ae]">
                <input type="checkbox" checked={engineInputs.oil_thermostat_open !== false} disabled={canLive}
                  onChange={(e) => onEngineInputChange("oil_thermostat_open", e.target.checked)} />
                Oil thermostat {engineInputs.oil_thermostat_open === false ? "stuck (bypass)" : "working"}
              </label>
            </div>
          </>
        )}
      </div>
      </div>
      </div>

      {/* ── Bottom section: Full width Start/Pause Simulation button ── */}
      <div className="relative z-10 pt-1">
        {!started ? (
          <button
            className={`flex w-full items-center justify-center gap-2 rounded-md py-3 text-[13px] font-bold uppercase tracking-[0.1em] transition-[background-color,transform] active:scale-[0.99] ${
              isSignedIn
                ? "bg-[#ff611b] text-[#180b06] hover:bg-[#ff7c37]"
                : "border border-[#7b3c21] bg-[#25130d] text-[#ff9b69] hover:bg-[#361b11]"
            }`}
            onClick={onStart}
          >
            {/* Clicking while signed out still calls onStart - the actual page.tsx
                handler redirects to /login itself, this is just the visual cue. */}
            <Play size={14} className="fill-current" /> {isSignedIn ? "Start Simulation" : "Sign In to Simulate"}
          </button>
        ) : (
          <button
            className={`flex w-full items-center justify-center gap-2 rounded-md py-3 text-[13px] font-bold uppercase tracking-[0.1em] transition-[background-color,transform] active:scale-[0.99] ${
              paused
                ? "bg-[#ff611b] text-[#180b06] hover:bg-[#ff7c37]"
                : "border border-[#7b3c21] bg-[#25130d] text-[#ff9b69] hover:bg-[#361b11]"
            }`}
            onClick={onTogglePause}
          >
            {paused ? <Play size={14} className="fill-current" /> : <Pause size={14} className="fill-current" />}
            {paused ? "Resume Simulation" : "Pause Simulation"}
          </button>
        )}
      </div>
    </section>
  );
}

export default memo(Meters);
