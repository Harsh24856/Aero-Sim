"use client";

import dynamic from "next/dynamic";
import type { EngineId } from "@/lib/engines";

// three.js is most of a megabyte: it loads on its own, after the page around it.
const EngineCanvas = dynamic(() => import("@/components/EngineCanvas"), { ssr: false });

export const preloadEngine = (id: EngineId) => { void import("@/components/EngineCanvas").then((m) => m.preloadEngine(id)); };

export default function EngineViewer({ id }: { id: EngineId }) {
  return <EngineCanvas id={id} />;
}
