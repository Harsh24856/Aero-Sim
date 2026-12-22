"use client";

import { useEffect } from "react";
import { usePathname } from "next/navigation";

// The home page runs its own scroll choreography, and the cockpit keeps native scrolling:
// its panels scroll on their own and its frames are spent on the flight.
const OWN_SCROLL = ["/", "/home", "/simulate"];

/** Lenis and the scroll reveals, loaded after the page is interactive. */
export default function SmoothScroll() {
  const pathname = usePathname();

  useEffect(() => {
    if (OWN_SCROLL.includes(pathname) || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let stop = () => {};
    let cancelled = false;
    import("@/lib/scroll").then(({ startLenis, startReveals, ScrollTrigger }) => {
      if (cancelled) return;
      // Touch already scrolls with inertia of its own.
      const smooth = matchMedia("(pointer: fine)").matches ? startLenis({ anchors: true, allowNestedScroll: true }) : null;
      const endReveals = startReveals();
      // Pages grow when their data lands; the trigger positions must follow.
      const ro = new ResizeObserver(() => ScrollTrigger.refresh());
      ro.observe(document.body);
      stop = () => { ro.disconnect(); endReveals(); smooth?.stop(); };
    });
    return () => { cancelled = true; stop(); };
  }, [pathname]);

  return null;
}
