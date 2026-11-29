"use client";

import dynamic from "next/dynamic";
import { Component, useMemo, type ReactNode } from "react";
import type { RawTelemetry } from "@/components/Meters";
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

const Unavailable = () => <div className="flex h-full items-center justify-center text-xs opacity-70">3D view unavailable</div>;

const GROUP_LABEL: Record<string, string> = {
  cylinder: "Cylinders", exhaust: "Exhaust", oil: "Oil system", ignition: "Ignition", intake: "Intake",
  fuel: "Fuel system", boost: "Boost / turbo", cooling: "Cooling", prop: "Propeller",
};

// margins ride on the live frame (physics margins(): 1 = nominal, 0 = limit) but are not in RawTelemetry.
type Frame = RawTelemetry & { margins?: { cht?: number; egt?: number; oil_temp?: number } };
const fmt = (v?: number) => (typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(1)} °C` : "—");

export default function EngineHeatmap({ engineModel, telemetry, faultsPresent }: {
  engineModel: string; telemetry: RawTelemetry | null; faultsPresent?: string[];
}) {
  const t = telemetry as Frame | null;
  const groups = useMemo(() => [...faultGroups(faultsPresent)], [faultsPresent]);
  return (
    <section aria-label="Engine heatmap" className="rounded-lg border border-white/10 bg-black/30 p-3 text-sm">
      <h3 className="mb-2 font-semibold">Engine heatmap</h3>
      <div className="h-64 w-full overflow-hidden rounded">
        <View3DBoundary><Canvas3D engine={engineModel} margins={t?.margins} faultsPresent={faultsPresent} /></View3DBoundary>
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
        <li>CHT (lumped CHT, all cylinders): {fmt(t?.cht)}</li>
        <li>EGT: {fmt(t?.egt)}</li>
        <li>Oil temp: {fmt(t?.oil_temp)}</li>
      </ul>
      <p className="mt-1 text-xs opacity-70">Blue = nominal, yellow = midway, red = at limit.</p>
      <ul className="mt-1" aria-label="Faulty subsystems">
        {groups.map((g) => <li key={g} className="text-red-400">{GROUP_LABEL[g] ?? g} — fault</li>)}
      </ul>
    </section>
  );
}
