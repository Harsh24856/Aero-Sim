"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Scale, X } from "lucide-react";
import EngineViewer, { preloadEngine } from "@/components/EngineViewer";
import Footer from "@/components/Footer";
import Navbar from "@/components/Navbar";
import { API } from "@/lib/api";
import { COMPARE_ROWS, ENGINES, type EngineId } from "@/lib/engines";

// What the physics API says about the AI service (GET /engines). null while asking.
type AiStatus = { online: boolean; valid: string[]; placeholders: string[] } | null;

function aiBadge(ai: AiStatus, id: string): { label: string; ready: boolean; title?: string } {
  if (!ai) return { label: "AI ...", ready: false };
  if (!ai.online) return { label: "AI offline", ready: false, title: "The AI service is not running. Flights still work, without diagnostics." };
  if (!ai.valid.includes(id)) return { label: "No AI model", ready: false };
  if (ai.placeholders.includes(id)) {
    return { label: "AI stand-in", ready: false, title: "Diagnosed with the 914's models until this engine's own are trained" };
  }
  return { label: "AI ready", ready: true };
}

export default function EnginePage() {
  const router = useRouter();
  const [picked, setPicked] = useState<EngineId>("Rotax_914_ULF");
  const [launching, setLaunching] = useState(false);
  const [ai, setAi] = useState<AiStatus>(null);
  const compare = useRef<HTMLDialogElement>(null);
  const engine = ENGINES.find((e) => e.id === picked)!;

  useEffect(() => {
    fetch(`${API}/engines`)
      .then((r) => r.json())
      .then((e) => setAi({ online: !!e.ai_online, valid: e.ai_valid_engines ?? [], placeholders: e.ai_placeholder_engines ?? [] }))
      .catch(() => setAi({ online: false, valid: [], placeholders: [] }));   // backend down
  }, []);
  const readyCount = ENGINES.filter((e) => aiBadge(ai, e.id).ready).length;

  const launch = async (id: EngineId) => {
    setLaunching(true);
    try {
      await fetch(`${API}/select_engine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine_model: id }),
      });
    } catch {
      // Backend down is handled gracefully in /simulate
    }
    router.push(`/simulate?engine=${id}`);
  };

  return (
    <>
      <Navbar />
      <main id="main" className="wrap flex-1 pb-16 pt-24 md:pt-28">
        <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
          <h1 className="h1">Pick an engine</h1>
          <p className="pb-1 text-sm text-on-surface-variant" role="status">
            {ai === null ? "Checking AI..." : ai.online ? `${readyCount} of ${ENGINES.length} AI twins ready` : "AI offline"}
          </p>
        </div>

        <div className="mt-8 grid gap-5 lg:grid-cols-12">
          {/* The chosen engine */}
          <section aria-label={engine.name} className="stage flex flex-col lg:col-span-8">
            <div className="relative h-[42vh] min-h-64 lg:h-auto lg:min-h-[26rem] lg:flex-1"><EngineViewer id={picked} /></div>
            <div key={picked} className="enter grid gap-6 border-t border-outline-variant/50 bg-[#0f0b09] p-5 md:grid-cols-[1fr_auto] md:items-end md:p-6">
              <div>
                <h2 className="h2 normal-case">{engine.name}</h2>
                <p className="mt-2 max-w-[52ch] text-on-surface-variant">{engine.useCase}</p>
                <dl className="mt-5 flex flex-wrap gap-x-10 gap-y-4">
                  {[["Power", `${engine.hp} hp`], ["Torque", `${engine.torqueNm} Nm`], ["Dry mass", `${engine.massKg} kg`],
                    ["Full power to", engine.critAlt === "None" ? "Sea level" : engine.critAlt]].map(([k, v]) => (
                    <div key={k}><dt className="k">{k}</dt><dd className="num mt-1 text-xl">{v}</dd></div>
                  ))}
                </dl>
              </div>
              <button type="button" onClick={() => launch(picked)} disabled={launching} className="btn btn-primary md:min-w-44">
                {launching ? "Opening cockpit..." : <>Fly the {engine.short} <ArrowRight size={16} aria-hidden /></>}
              </button>
            </div>
          </section>

          {/* All four, with each one's AI status */}
          <div className="flex flex-col gap-3 lg:col-span-4">
            <div role="group" aria-label="Engines" className="grid flex-1 gap-3 sm:grid-cols-2 lg:grid-cols-1">
              {ENGINES.map((e) => {
                const badge = aiBadge(ai, e.id);
                const on = e.id === picked;
                return (
                  <button key={e.id} type="button" aria-pressed={on} disabled={launching}
                    onPointerEnter={() => preloadEngine(e.id)} onClick={() => setPicked(e.id)}
                    className={`card card-link flex flex-col justify-center gap-1.5 p-4 text-left ${on ? "!border-tertiary !bg-surface-container-high" : ""}`}>
                    <span className="flex items-center justify-between gap-3">
                      <span className="h3">{e.short}</span>
                      <span className="num text-xl">{e.hp}<span className="ml-1 text-sm text-on-surface-variant">hp</span></span>
                    </span>
                    <span className="flex items-center justify-between gap-3">
                      <span className="text-sm text-on-surface-variant">{e.induction}</span>
                      <span title={badge.title} className={`chip shrink-0 ${badge.ready ? "chip-on" : ""}`}>{badge.label}</span>
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <button type="button" onClick={() => compare.current?.showModal()} className="btn btn-ghost"><Scale size={16} aria-hidden /> Compare all</button>
              <Link href="/engine_info" className="link px-1 py-3">Technical report</Link>
            </div>
          </div>
        </div>
      </main>
      <Footer />

      {/* A click on the backdrop lands on the dialog element itself. */}
      <dialog ref={compare} aria-labelledby="compare-title" data-lenis-prevent className="dialog"
        onClick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
        <div>
          <div className="flex items-center justify-between border-b border-outline-variant/50 px-5 py-3">
            <h2 id="compare-title" className="h3">Engine comparison</h2>
            <button type="button" aria-label="Close" onClick={() => compare.current?.close()}
              className="grid h-11 w-11 place-items-center rounded-lg text-on-surface-variant transition-colors hover:text-primary"><X size={18} /></button>
          </div>
          <div className="overflow-x-auto p-5">
            <table className="w-full min-w-[44rem] text-left text-sm">
              <thead>
                <tr>
                  <th scope="col" className="k w-28 pb-3">Spec</th>
                  {ENGINES.map((e) => <th key={e.id} scope="col" className="h3 pb-3 pr-4">{e.short}</th>)}
                </tr>
              </thead>
              <tbody>
                {COMPARE_ROWS.map(([label, value]) => (
                  <tr key={label} className="border-t border-outline-variant/40 align-top">
                    <th scope="row" className="py-3 pr-4 font-normal text-on-surface-variant">{label}</th>
                    {ENGINES.map((e) => <td key={e.id} className="py-3 pr-4 tabular-nums">{value(e)}</td>)}
                  </tr>
                ))}
                <tr className="border-t border-outline-variant/40">
                  <td />
                  {ENGINES.map((e) => (
                    <td key={e.id} className="pr-4 pt-4">
                      <button type="button" disabled={launching} onClick={() => launch(e.id)} className="btn btn-ghost">Fly {e.short}</button>
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </dialog>
    </>
  );
}
