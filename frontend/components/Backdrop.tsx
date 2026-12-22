"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { hasWebGL } from "@/lib/webgl";

const KINDS = {
  dither: dynamic(() => import("@/components/backdrops/Dither"), { ssr: false }),
  silk: dynamic(() => import("@/components/backdrops/Silk"), { ssr: false }),
  fog: dynamic(() => import("@/components/backdrops/Fog"), { ssr: false }),
};

/**
 * Animated art behind a header. The static gradient is always there; the shader joins it
 * once the page is idle, and its WebGL context goes when the block leaves the screen.
 * Phones, reduced motion and data-saver keep the gradient only.
 */
export default function Backdrop({ kind, className = "" }: { kind: keyof typeof KINDS; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [on, setOn] = useState(false);

  useEffect(() => {
    const saveData = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData;
    if (saveData || !matchMedia("(pointer: fine) and (prefers-reduced-motion: no-preference)").matches) return;
    let io: IntersectionObserver | undefined;
    // Safari has no requestIdleCallback.
    const t = setTimeout(() => {
      if (!ref.current || !hasWebGL()) return;
      io = new IntersectionObserver(([e]) => setOn(e.isIntersecting));
      io.observe(ref.current);
    }, 400);
    return () => { clearTimeout(t); io?.disconnect(); };
  }, []);

  const Art = KINDS[kind];
  return (
    <div ref={ref} aria-hidden className={`backdrop pointer-events-none absolute inset-0 overflow-hidden ${className}`}>
      {on && <div className="backdrop-art absolute inset-0"><Art /></div>}
    </div>
  );
}
