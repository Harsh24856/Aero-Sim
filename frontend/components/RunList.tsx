import Link from "next/link";
import { ChevronRight } from "lucide-react";
import ModelBadge from "@/components/ModelBadge";
import { engineName } from "@/lib/engines";
import { missionName } from "@/lib/missionPresets";
import { outcomeOf, pct, rulOf, when, type Run } from "@/lib/runs";
import { modelVersionOf } from "@/lib/timeScale";

const ROW = "grid grid-cols-[1fr_auto_auto] items-center gap-x-4 gap-y-2 px-4 md:grid-cols-[1fr_10rem_4rem_4rem_1rem] md:px-5";

/** Recorded flights, newest first, each opening its telemetry. */
export default function RunList({ runs }: { runs: Run[] }) {
  return (
    <div className="card overflow-hidden">
      <div className={`${ROW} hidden border-b border-outline-variant/50 py-3 md:grid`} aria-hidden>
        <span className="k">Flight</span><span className="k">Outcome</span><span className="k text-right">Health</span><span className="k text-right">RUL</span>
      </div>
      <ul className="divide-y divide-outline-variant/35">
        {runs.map((r) => {
          const outcome = outcomeOf(r.outcome);
          const mission = missionName(r.mission);
          return (
            <li key={r.id}>
              <Link href={`/telemetry/${r.id}`} className={`${ROW} py-3.5 transition-colors hover:bg-surface-container-high`}>
                <span className="col-span-3 min-w-0 md:col-span-1">
                  <span className="block truncate font-medium text-primary">{engineName(r.engine_model)}<ModelBadge version={modelVersionOf(r)} /></span>
                  <span className="block truncate text-sm text-on-surface-variant">
                    {when(r.started_at)}{mission && <span className="ml-3 text-primary/80">{mission}</span>}
                  </span>
                </span>
                <span><span className={`chip ${outcome.chip}`}>{outcome.label}</span></span>
                <span className="text-right tabular-nums text-primary"><span className="mr-1.5 text-sm text-on-surface-variant md:sr-only">Health</span>{pct(r.final_health_percent)}</span>
                <span className="text-right tabular-nums text-primary"><span className="mr-1.5 text-sm text-on-surface-variant md:sr-only">RUL</span>{pct(rulOf(r))}</span>
                <ChevronRight size={16} className="hidden text-on-surface-variant md:block" aria-hidden />
              </Link>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function RunListSkeleton({ rows = 5 }: { rows?: number }) {
  return (
    <div className="grid gap-2" role="status" aria-label="Loading flights">
      {Array.from({ length: rows }, (_, i) => <div key={i} className="skel h-16" />)}
    </div>
  );
}
