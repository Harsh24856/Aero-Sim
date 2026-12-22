import Link from "next/link";
import type { ReactNode } from "react";
import { ArrowLeft } from "lucide-react";
import ModelBadge from "@/components/ModelBadge";
import Navbar from "@/components/Navbar";
import { engineName } from "@/lib/engines";
import { missionName } from "@/lib/missionPresets";
import { outcomeOf, when } from "@/lib/runs";
import { modelVersionOf } from "@/lib/timeScale";

type FlightMeta = {
  id: number; engine_model: string; started_at: string; ended_at: string | null;
  outcome: string | null; model_version: string | null; mission?: string | null;
};

/** The frame of the three pages about one flight: its detail, report and replay. */
export default function FlightPage({ back, title, sim, loading, actions, children }: {
  back: { href: string; label: string };
  title?: string;
  sim: FlightMeta | null;
  loading: boolean;
  actions?: ReactNode;
  children?: ReactNode;
}) {
  const outcome = outcomeOf(sim?.outcome);
  const mission = missionName(sim?.mission);
  return (
    <>
      <Navbar />
      <main id="main" className="wrap flex-1 pb-20 pt-20 md:pt-24">
        <Link href={back.href} className="-ml-1 inline-flex items-center gap-2 px-1 py-3 text-sm text-on-surface-variant transition-colors hover:text-primary">
          <ArrowLeft size={16} aria-hidden /> {back.label}
        </Link>
        {loading ? (
          <div role="status" aria-label="Loading flight" className="mt-4 grid gap-5">
            <div className="skel h-16 max-w-xl" /><div className="skel h-36" /><div className="skel h-72" />
          </div>
        ) : !sim ? (
          <div className="card mt-4 px-6 py-14 text-center">
            <h1 className="h2">Flight not found</h1>
            <p className="mx-auto mt-3 max-w-md text-on-surface-variant">It does not exist, or it was recorded by a different account.</p>
            <Link href="/telemetry" className="btn btn-primary mt-6">Your flights</Link>
          </div>
        ) : (
          <>
            <header className="mt-2 flex flex-wrap items-end justify-between gap-x-8 gap-y-5">
              <div>
                <h1 className="h1">{title ?? engineName(sim.engine_model)}</h1>
                <p className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-on-surface-variant">
                  <span className={`chip ${outcome.chip}`}>{outcome.label}</span>
                  {title && <span className="text-primary">{engineName(sim.engine_model)}</span>}
                  {mission && <span className="text-primary">{mission}</span>}
                  <span>{when(sim.started_at)}{sim.ended_at && ` to ${when(sim.ended_at)}`}</span>
                  <span>Flight {sim.id}<ModelBadge version={modelVersionOf(sim)} /></span>
                </p>
              </div>
              {actions}
            </header>
            {children}
          </>
        )}
      </main>
    </>
  );
}

export function Stat({ label, value, big, tone, children }: { label: string; value: ReactNode; big?: boolean; tone?: string; children?: ReactNode }) {
  return (
    <div>
      <dt className="text-sm text-on-surface-variant">{label}</dt>
      <dd>
        <span className={`num mt-1 block ${big ? "text-6xl" : "text-3xl"} ${tone ?? (big ? "!text-tertiary" : "")}`}>{value}</span>
        {children && <span className="mt-1.5 block text-sm text-on-surface-variant">{children}</span>}
      </dd>
    </div>
  );
}

/** Instrument readings by system: [label, value, second unit]. */
export type Readings = { title: string; items: [string, string, string?][] }[];

export function ReadingGroups({ groups }: { groups: Readings }) {
  return (
    <div className="grid gap-x-10 gap-y-8 sm:grid-cols-2 lg:grid-cols-4">
      {groups.map((g) => (
        <div key={g.title} className="border-t border-outline-variant/60 pt-4">
          <h3 className="h3">{g.title}</h3>
          <dl className="mt-3 space-y-2 text-sm">
            {g.items.map(([label, value, secondary]) => (
              <div key={label} className="flex items-baseline justify-between gap-3">
                <dt className="text-on-surface-variant">{label}</dt>
                <dd className="text-right tabular-nums text-primary">
                  {value}{secondary && <span className="ml-2 text-on-surface-variant">{secondary}</span>}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      ))}
    </div>
  );
}
