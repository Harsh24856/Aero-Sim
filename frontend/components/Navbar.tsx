"use client";

import Link from "next/link";
import Image from "next/image";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { CircleUserRound, Menu, X } from "lucide-react";
import { supabase } from "@/lib/supabase";

const LINKS: { href: string; label: string; active: (p: string) => boolean }[] = [
  { href: "/home", label: "Simulator", active: (p) => ["/", "/home", "/simulate", "/engine"].includes(p) },
  { href: "/engine_info", label: "Engines", active: (p) => p === "/engine_info" },
  { href: "/mission", label: "Mission", active: (p) => p.startsWith("/mission") },
  { href: "/telemetry", label: "Telemetry", active: (p) => p.startsWith("/telemetry") },
  { href: "/about_us", label: "About Us", active: (p) => p === "/about_us" },
];

export default function Navbar() {
  const pathname = usePathname();
  const [isSignedIn, setIsSignedIn] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => setIsSignedIn(Boolean(data.session)));
    const { data: listener } = supabase.auth.onAuthStateChange((_event, session) => setIsSignedIn(Boolean(session)));
    return () => listener.subscription.unsubscribe();
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setMenuOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [menuOpen]);

  const links = LINKS.map((l) => ({ ...l, on: l.active(pathname) }));

  return (
    <nav aria-label="Main" className="fixed top-0 z-50 w-full border-b border-outline-variant/50 bg-[#0b0908]/95">
      <div className="flex h-16 items-center justify-between px-4 md:px-6">
        {/* The bar variant of the logo drops the strapline, which would render 2px tall here.
            unoptimized: next/image does not run SVGs through its optimiser. */}
        <Link href="/home" aria-label="AERO-SIM home" className="flex shrink-0 items-center">
          <Image src="/aero-sim-logo-bar.svg" alt="AERO-SIM" width={1060} height={328} priority unoptimized className="h-9 w-auto md:h-10" />
        </Link>

        <div className="hidden h-full items-center gap-1 md:flex">
          {links.map((l) => (
            <Link key={l.href} href={l.href} aria-current={l.on ? "page" : undefined}
              className={`flex h-full items-center border-b-2 px-3 text-sm font-medium transition-colors ${
                l.on ? "border-tertiary text-primary" : "border-transparent text-on-surface-variant hover:text-primary"
              }`}>
              {l.label}
            </Link>
          ))}
        </div>

        <div className="flex items-center gap-1 text-primary">
          <button type="button" className="grid h-11 w-11 place-items-center transition-colors hover:text-tertiary md:hidden"
            aria-label={menuOpen ? "Close menu" : "Open menu"} aria-expanded={menuOpen} aria-controls="mobile-nav"
            onClick={() => setMenuOpen((v) => !v)}>
            {menuOpen ? <X size={22} /> : <Menu size={22} />}
          </button>
          <Link href={isSignedIn ? "/dashboard" : "/login"} aria-label={isSignedIn ? "Open dashboard" : "Sign in"}
            className="grid h-11 w-11 place-items-center transition-colors hover:text-tertiary">
            <CircleUserRound size={22} className={isSignedIn ? "text-tertiary" : undefined} />
          </Link>
        </div>
      </div>
      {menuOpen && (
        <div id="mobile-nav" className="enter border-t border-outline-variant/50 px-4 py-2 md:hidden">
          {links.map((l) => (
            <Link key={l.href} href={l.href} onClick={() => setMenuOpen(false)} aria-current={l.on ? "page" : undefined}
              className={`block py-3 text-base font-medium ${l.on ? "text-tertiary" : "text-on-surface-variant hover:text-primary"}`}>
              {l.label}
            </Link>
          ))}
        </div>
      )}
    </nav>
  );
}
