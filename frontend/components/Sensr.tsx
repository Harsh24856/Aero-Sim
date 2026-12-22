"use client";

import { memo } from "react";
import { type RawTelemetry, SENSOR_FIELDS, SENSOR_FIELDS_V4 } from "@/lib/telemetry";
import { isV4Family } from "@/lib/timeScale";

/** One instrument. It takes finished text, so it redraws only when a digit changes. */
const Cell = memo(function Cell({ label, value, unit }: { label: string; value: string; unit: string }) {
  return (
    <div className="min-w-0 rounded-md border border-[#2c211b] bg-[#0d0e0d] px-2 py-1.5">
      <div className="truncate text-[11px] text-[#bca18e]" title={label}>{label}</div>
      <div className="mt-0.5 font-mono text-[13px] tabular-nums text-[#efe0d5]">
        {value}{unit && <span className="ml-1 text-[11px] text-[#aa8f7f]">{unit}</span>}
      </div>
    </div>
  );
});

/** Every raw sensor readout. The flight controls live in Meters.tsx. */
export default function Sensr({ rawTelemetry = null }: { rawTelemetry?: RawTelemetry | null }) {
  const fields = rawTelemetry?.physics_version && !isV4Family(rawTelemetry.physics_version) ? SENSOR_FIELDS : SENSOR_FIELDS_V4;
  return (
    <aside className="panel-shell flex h-full max-h-[45vh] min-h-0 flex-col overflow-hidden p-2.5 md:max-h-none">
      <h2 className="panel-heading">Sensors</h2>
      <div className="mt-2.5 min-h-0 flex-1 overflow-y-auto" tabIndex={0} role="group" aria-label="Sensor readings">
        {!rawTelemetry && <div className="mb-2 text-xs text-[#aa8f7f]">All sensors (waiting for data)</div>}
        <div className="grid grid-cols-2 gap-1.5 pr-1">
          {fields.map(({ key, label, unit, decimals = 1, convert }) => {
            const raw = rawTelemetry?.[key];
            const value = typeof raw === "number" ? (convert ? convert(raw) : raw).toFixed(decimals) : "--";
            return <Cell key={key} label={label} unit={unit} value={value} />;
          })}
        </div>
      </div>
    </aside>
  );
}
