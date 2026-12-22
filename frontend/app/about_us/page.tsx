import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Check } from "lucide-react";
import Backdrop from "@/components/Backdrop";
import ContactForm from "@/components/ContactForm";
import Footer from "@/components/Footer";
import Navbar from "@/components/Navbar";
import { AI_SCORES, ENGINES } from "@/lib/engines";

export const metadata: Metadata = {
  title: "About AERO-SIM | UAV engine digital twin",
  description: "How the AERO-SIM digital twin works: the physics, the healthy copy that flies beside the engine, and the AI that reads both.",
};

const CAPABILITIES = [
  { title: "A real-physics engine", text: "Each Rotax engine is modelled layer by layer at 100 Hz with its own hardware: carburettors or injection, naturally aspirated or turbocharged. Weather, fuel and installation are live inputs." },
  { title: "A healthy copy beside it", text: "The same engine without its faults flies the same throttle, altitude and weather. The gap between the two is the clearest sign of damage, and the heat of the day cancels out." },
  { title: "Five specialist networks", text: "One network per question reads the last 128 seconds of 39 channels: is anything wrong, which part, how bad, which sensor is lying, how worn is the engine." },
  { title: "Engine or sensor", text: "Twelve instruments can each fail six ways: bias, drift, stuck, noise, spike or dropout. The AI tells a failed thermocouple from a failing engine." },
  { title: "Sorties that matter", text: "Endurance, high altitude, hot and high, rapid throttle, in-flight fault isolation. Any fault can also be injected or cleared by hand, with the truth shown beside the AI's answer." },
  { title: "Engines that keep their hours", text: "Hour meters run 180 times faster than flight time, so wear builds up during a flight. Telemetry, maintenance events and reports stay with each engine." },
];

const WORKFLOW = [
  { title: "Pick an engine", text: "A Rotax 912, 914, 915 or 916, in a demo condition or continuing from its own hour meter." },
  { title: "Fly it", text: "By hand, or on a mission sortie. Weather and fuel sit under Engine inputs." },
  { title: "Break something", text: "Inject a fault or fail a sensor, and watch the engine leave its healthy twin." },
  { title: "Read the call", text: "After 128 seconds the AI names the problem, its severity and the hours left." },
  { title: "Land", text: "The report, the replay and the hour meter carry on to the next flight." },
];

const BLOCKS = [
  { name: "Physics twin", file: "backend/twin_v5.py", text: "Flies the engine at 100 Hz with its faults and wear, next to the on-board twin on the same inputs, and reads 14 instruments once a second." },
  { name: "Simulation loop", file: "backend/main.py", text: "Streams frames over a WebSocket at 20 Hz, runs missions, the CAN bus and fault injection, and guards every stage: a failure costs one feature, not the flight." },
  { name: "Inference service", file: "backend/aiv5.py", text: "Runs in its own process with its own environment. It answers once a second, and refuses to start if its input list differs from the twin's." },
  { name: "Cockpit", file: "frontend/", text: "Shows the gauges, the engine against its twin, and the AI's answer beside the truth the AI never sees." },
];

const TRACEABILITY = [
  "Every score comes from flights the models never saw, split by flight so that no flight is in two sets.",
  "Each engine ships its own models, scalers and manifest, with a cut-off per fault and an error band on remaining life.",
  "The physics keeps flying when the AI service or the database is offline.",
  "Remaining life is counted in engine hours against that engine's overhaul interval.",
];

// The physics signal chain in order, with the engines that have each block.
const LAYERS: { name: string; on?: string }[] = [
  { name: "Atmosphere" }, { name: "Air filter" },
  { name: "Turbocharger and wastegate", on: "914, 915, 916" }, { name: "Intercooler", on: "915, 916" },
  { name: "Throttle body" }, { name: "Volumetric efficiency" }, { name: "Air mass flow" },
  { name: "Carburettor", on: "912, 914" }, { name: "Fuel injection", on: "915, 916" },
  { name: "Combustion" }, { name: "Otto cycle and knock" }, { name: "Friction and pumping" },
  { name: "Exhaust" }, { name: "Propeller" }, { name: "Shaft" },
  { name: "Thermal network" }, { name: "Lubrication" }, { name: "Electrical" },
  { name: "Aerodynamics" }, { name: "Vibration" }, { name: "Life and margins" },
];

export default function AboutUsPage() {
  return (
    <>
      <Navbar />
      <main id="main" className="flex-1">
        <header className="relative">
          <Backdrop kind="fog" />
          <div className="wrap relative pb-24 pt-28 md:pb-32 md:pt-36">
            <h1 className="h1 max-w-[28ch]">Understand the machine before it becomes a problem.</h1>
            <p className="lead !text-primary/85">AERO-SIM is a digital twin of the Rotax engines that fly long-endurance UAVs, watched by an AI.</p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/engine" className="btn btn-primary">Open the simulator <ArrowRight size={16} aria-hidden /></Link>
              <Link href="/engine_info" className="btn btn-ghost bg-background/60">Technical report</Link>
            </div>
          </div>
        </header>

        <div className="wrap space-y-24 pb-24 md:space-y-32">
          <section>
            <h2 className="h2" data-reveal>What it does</h2>
            <div className="mt-8 grid gap-5 md:grid-cols-2">
              {CAPABILITIES.slice(0, 2).map((c, i) => (
                <div key={c.title} data-reveal className={`rounded-xl p-6 md:p-8 ${i ? "border border-tertiary/50" : "bg-tertiary/15"}`}>
                  <h3 className="font-headline-display text-2xl font-semibold tracking-tight text-primary">{c.title}</h3>
                  <p className="mt-3 max-w-[52ch] leading-relaxed text-primary/80">{c.text}</p>
                </div>
              ))}
            </div>
            <div className="mt-10 grid gap-x-10 gap-y-8 sm:grid-cols-2 lg:grid-cols-4">
              {CAPABILITIES.slice(2).map((c) => (
                <div key={c.title} data-reveal>
                  <h3 className="h3">{c.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-on-surface-variant">{c.text}</p>
                </div>
              ))}
            </div>
          </section>

          <section>
            <h2 className="h2" data-reveal>How a flight goes</h2>
            <ol className="mt-8 max-w-3xl border-l border-tertiary/50">
              {WORKFLOW.map((w) => (
                <li key={w.title} data-reveal className="grid gap-1 pb-8 pl-6 last:pb-0 sm:grid-cols-[11rem_1fr] sm:gap-6 md:pl-10">
                  <h3 className="h3">{w.title}</h3>
                  <p className="leading-relaxed text-on-surface-variant">{w.text}</p>
                </li>
              ))}
            </ol>
          </section>

          <section className="grid gap-10 lg:grid-cols-12">
            <div className="lg:col-span-4" data-reveal>
              <div className="lg:sticky lg:top-28">
                <h2 className="h2">System architecture</h2>
                <p className="lead">Three processes and one shared contract between them.</p>
                <p className="mt-6 text-sm leading-relaxed text-on-surface-variant">
                  On real hardware, <span className="font-mono text-primary">can_ingest.py</span> bridges a SocketCAN bus into the same endpoints, so the twin can shadow an actual engine. While the aircraft is on the bus it owns the set-points and the cockpit&rsquo;s controls lock.
                </p>
              </div>
            </div>
            <ol className="grid gap-3 lg:col-span-8">
              {BLOCKS.map((b) => (
                <li key={b.name} data-reveal className="card p-6">
                  <h3 className="flex flex-wrap items-baseline justify-between gap-x-4">
                    <span className="font-headline-display text-xl font-semibold tracking-tight text-primary">{b.name}</span>
                    <span className="font-mono text-sm text-on-surface-variant">{b.file}</span>
                  </h3>
                  <p className="mt-2 max-w-[65ch] leading-relaxed text-on-surface-variant">{b.text}</p>
                </li>
              ))}
            </ol>
          </section>

          <section>
            <h2 className="h2" data-reveal>Measured on unseen flights</h2>
            <p className="lead" data-reveal>About 900 held-out flights per engine. The remaining-life error is a share of the overhaul interval; lower is better.</p>
            <div className="mt-8 grid gap-px overflow-hidden rounded-xl border border-outline-variant/50 bg-outline-variant/50 sm:grid-cols-2 lg:grid-cols-4" data-reveal>
              {ENGINES.map((e) => {
                const s = AI_SCORES[e.id].v;
                return (
                  <div key={e.id} className="bg-background p-6">
                    <h3 className="h3">{e.short}</h3>
                    <dl className="mt-4 space-y-4">
                      <div><dd className="num text-4xl !text-tertiary">{s.det}</dd><dt className="text-sm text-on-surface-variant">fault recall at 95% precision</dt></div>
                      <div><dd className="num text-2xl">{s.diag}</dd><dt className="text-sm text-on-surface-variant">fault naming, macro F1</dt></div>
                      <div><dd className="num text-2xl">{s.rul}</dd><dt className="text-sm text-on-surface-variant">remaining-life error</dt></div>
                    </dl>
                  </div>
                );
              })}
            </div>
            <ul className="mt-8 grid gap-x-10 gap-y-4 md:grid-cols-2">
              {TRACEABILITY.map((t) => (
                <li key={t} data-reveal className="flex gap-3 leading-relaxed text-on-surface-variant"><Check size={18} className="mt-1 shrink-0 text-tertiary" aria-hidden />{t}</li>
              ))}
            </ul>
          </section>

          <section>
            <h2 className="h2" data-reveal>The engine, layer by layer</h2>
            <p className="lead" data-reveal>Every engine runs this chain in order. The highlighted blocks depend on the hardware.</p>
            <ol className="mt-8 flex flex-wrap gap-2" data-reveal>
              {LAYERS.map((l) => (
                <li key={l.name} className={`rounded-lg border px-3.5 py-2.5 text-sm text-primary ${l.on ? "border-tertiary/60 bg-tertiary/10" : "border-outline-variant/60"}`}>
                  {l.name}{l.on && <span className="ml-2 text-tertiary">{l.on}</span>}
                </li>
              ))}
            </ol>
            <a href="/uav-piston-engine-diagram.html" target="_blank" rel="noopener noreferrer" className="link mt-6 py-2">Diagram of the earlier v3 plant model</a>
          </section>

          <section className="grid gap-10 lg:grid-cols-[2fr_3fr]">
            <div data-reveal>
              <h2 className="h2">Let&rsquo;s talk propulsion</h2>
              <p className="lead">Questions about the twin, the engine data or the models, or an idea for working together: send us a note.</p>
              <a href="mailto:contact@aero-sim.com" className="link mt-5 py-2 text-lg">contact@aero-sim.com</a>
            </div>
            <div data-reveal><ContactForm /></div>
          </section>
        </div>
      </main>
      <Footer />
    </>
  );
}
