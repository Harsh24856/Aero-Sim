"use client";

import dynamic from "next/dynamic";
import { Component, memo, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { faultGroups } from "@/lib/heatmap";

const Canvas3D = dynamic(() => import("@/components/EngineHeatmapCanvas"), {
  ssr: false,
  loading: () => <div className="h-full w-full animate-pulse bg-white/5" />,
});

// A missing GLB or a WebGL failure must cost only the 3D view, never the cockpit.
class View3DBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch(e: Error) { console.warn(`Engine heatmap 3D view unavailable: ${e.message}`); }
  render() {
    return this.state.failed
      ? <Unavailable />
      : this.props.children;
  }
}

const Unavailable = () => <div className="flex h-full items-center justify-center text-[12px] text-[#aa8f7f]">3D view unavailable</div>;

const GROUP_LABEL: Record<string, string> = {
  cylinder: "Cylinders", exhaust: "Exhaust", oil: "Oil system", ignition: "Ignition", intake: "Intake",
  fuel: "Fuel system", boost: "Boost / turbo", cooling: "Cooling", prop: "Propeller",
};

export type HeatReadings = { cht?: number; egt?: number; oil_temp?: number; margins?: { cht?: number; egt?: number; oil_temp?: number } };
const fmt = (v?: number) => (typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(1)} °C` : "--");

function EngineHeatmap({ engineModel, readings, faultsPresent }: {
  engineModel: string; readings: HeatReadings; faultsPresent?: string[];
}) {
  const groups = useMemo(() => [...faultGroups(faultsPresent)], [faultsPresent]);
  // The 3D engine sits below the cockpit: it loads as the pilot scrolls to it, and its
  // WebGL context goes when it is out of sight.
  const stage = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => setNear(e.isIntersecting));
    io.observe(stage.current!);
    return () => io.disconnect();
  }, []);
  return (
    <section aria-label="Engine heatmap" className="panel-shell flex flex-col p-4 text-[13px] text-[#d9c4b4]">
      <div className="text-[11px] uppercase tracking-[0.11em] text-[#bca18e]">Engine heatmap</div>
      <div ref={stage} className="mt-3 h-64 w-full flex-1 overflow-hidden rounded-md md:min-h-80">
        {near && <View3DBoundary><Canvas3D engine={engineModel} margins={readings.margins} faultsPresent={faultsPresent} /></View3DBoundary>}
      </div>
      <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 tabular-nums">
        <li>CHT (lumped CHT, all cylinders): {fmt(readings.cht)}</li>
        <li>EGT: {fmt(readings.egt)}</li>
        <li>Oil temp: {fmt(readings.oil_temp)}</li>
      </ul>
      <p className="mt-1 text-xs text-[#aa8f7f]">Blue is nominal, yellow is midway, red is at the limit.</p>
      <ul className="mt-1" aria-label="Faulty subsystems">
        {groups.map((g) => <li key={g} className="text-[#ff7a6b]">{GROUP_LABEL[g] ?? g}: fault</li>)}
      </ul>
    </section>
  );
}

export default memo(EngineHeatmap);
