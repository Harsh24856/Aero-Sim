"use client";

import { useEffect, useRef } from "react";

/** A 404 under a glass lens the visitor can drag across it. The lens bends a copy of this
 *  element, so its background must be opaque. */
export default function GlassNumber() {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let glass: { destroy(): void } | undefined;
    let cancelled = false;
    // After the display face: the lens copies the digits as they are at that moment.
    Promise.all([import("liquid-glass-js"), document.fonts.ready]).then(([{ default: LiquidGlass }]) => {
      if (cancelled || !ref.current) return;
      const r = ref.current.getBoundingClientRect();
      const size = Math.min(180, r.height * 0.72);
      glass = new LiquidGlass({
        background: ref.current, width: size, height: size, radius: size / 2, scale: 60, depth: size / 2.4, chroma: 0.12, edge: 0.6, glow: 0.1,
        x: r.left + r.width * 0.6 - size / 2, y: r.top + (r.height - size) / 2, zIndex: 20,
      });
    });
    return () => { cancelled = true; glass?.destroy(); };
  }, []);

  return (
    <div ref={ref} aria-hidden className="num w-full max-w-2xl select-none rounded-xl border border-outline-variant/60 text-center bg-[radial-gradient(80%_120%_at_50%_0,#5a2a0c,#120d0a_75%)] py-6 text-[clamp(7rem,24vw,15rem)] font-bold leading-none text-tertiary">
      404
    </div>
  );
}
