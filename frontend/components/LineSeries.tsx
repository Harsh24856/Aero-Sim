"use client";

import dynamic from "next/dynamic";

/** Validated together on the dark surface for colour-blind separation. */
export const SERIES = { orange: "#d97706", blue: "#3987e5", green: "#199e70" };

type Row = Record<string, unknown>;
export type LineSeriesProps = {
  data: Row[];
  x: string;
  lines: { key: string; name: string; color: string; bridge?: boolean }[];
  unit?: string;
  domain?: [number, number];
  xLabel?: (v: number) => string;
  /** Tooltip heading for a point. Default: its time. */
  tipLabel?: (row: Row | undefined) => string | undefined;
  gaps?: { x1: number; x2: number; label: string }[];
  syncId?: string;
};

// recharts is about 350 KB: it loads after the page, into a box already the right size.
const Chart = dynamic(() => import("@/components/LineSeriesChart"), { ssr: false, loading: () => <div className="skel h-full" /> });

export default function LineSeries({ className = "h-60", ...props }: LineSeriesProps & { className?: string }) {
  return <div className={className}><Chart {...props} /></div>;
}
