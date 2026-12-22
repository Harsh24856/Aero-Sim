"use client";

import { CartesianGrid, Legend, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { LineSeriesProps } from "@/components/LineSeries";

const AXIS = { stroke: "#6b5f55", tick: { fill: "#a8a099", fontSize: 12 }, tickLine: false };

export default function LineSeriesChart({ data, x, lines, unit = "", domain, xLabel = (v) => `${v}s`, tipLabel, gaps = [], syncId }: LineSeriesProps) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 6, right: 12, left: 0, bottom: 0 }} syncId={syncId}>
        <CartesianGrid stroke="#2a221c" vertical={false} />
        <XAxis dataKey={x} type="number" domain={["dataMin", "dataMax"]} tickFormatter={xLabel} minTickGap={32} {...AXIS} />
        <YAxis domain={domain} tickFormatter={(v) => `${v}${unit}`} width={64} axisLine={false} {...AXIS} />
        <Tooltip isAnimationActive={false}
          contentStyle={{ background: "#14100d", border: "1px solid #40352d", borderRadius: 8, fontSize: 13 }} itemStyle={{ color: "#f6f2ed" }}
          labelFormatter={(v, p) => tipLabel?.(p?.[0]?.payload) ?? `t = ${v}s`}
          formatter={(v) => (typeof v === "number" ? `${Math.round(v * 10) / 10}${unit}` : String(v))} />
        {lines.length > 1 && <Legend wrapperStyle={{ fontSize: 13 }} formatter={(name) => <span className="text-on-surface-variant">{name}</span>} />}
        {gaps.map((g) => (
          <ReferenceArea key={g.x1} x1={g.x1} x2={g.x2} fill="#40352d" fillOpacity={0.5} label={{ value: g.label, fill: "#a8a099", fontSize: 12 }} />
        ))}
        {lines.map((l) => (
          <Line key={l.key} type="linear" dataKey={l.key} name={l.name} stroke={l.color} strokeWidth={2} dot={data.length < 4}
            activeDot={{ r: 5, stroke: "#14100d", strokeWidth: 2 }} isAnimationActive={false} connectNulls={l.bridge} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
