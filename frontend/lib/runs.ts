import { modelVersionOf, rulPercentOf, tboHoursOf } from "@/lib/timeScale";

/** One recorded flight, as the lists show it. final_telemetry holds only the three values
 *  the lists compute with: the stored snapshot is over a hundred fields per run. */
export type Run = {
  id: number;
  engine_model: string;
  started_at: string;
  outcome: string | null;
  final_health_percent: number | null;
  final_rul_hours: number | null;
  model_version: string | null;
  tbo_hours: number | null;
  mission: string | null;
  final_telemetry: Record<string, unknown>;
};

export const RUN_COLUMNS =
  "id, engine_model, started_at, outcome, final_health_percent, final_rul_hours, model_version, tbo_hours, mission, " +
  "time:final_telemetry->time, wear:final_telemetry->wear, snapshot_tbo:final_telemetry->tbo_hours";

type RunRecord = Omit<Run, "final_telemetry"> & { time?: unknown; wear?: unknown; snapshot_tbo?: unknown };

export const toRuns = (rows: unknown): Run[] =>
  ((rows as RunRecord[] | null) ?? []).map(({ time, wear, snapshot_tbo, ...r }) =>
    ({ ...r, final_telemetry: { time, wear, tbo_hours: snapshot_tbo } }));

type RulRow = Pick<Run, "final_rul_hours" | "model_version" | "tbo_hours"> & { final_telemetry: Record<string, unknown> | null };

export function elapsedOf(row: Pick<RulRow, "final_telemetry">): number | undefined {
  const t = row.final_telemetry?.time;
  return typeof t === "number" ? t : undefined;
}

/** Remaining life at the end of a run, in percent. */
export const rulOf = (row: RulRow): number | null =>
  row.final_rul_hours == null ? null : rulPercentOf(row.final_rul_hours, modelVersionOf(row), elapsedOf(row), tboHoursOf(row));

export const pct = (v: number | null | undefined) => (v == null ? "--" : `${v.toFixed(0)}%`);

export const average = (values: (number | null)[]): number | null => {
  const v = values.filter((x): x is number => x != null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};

const OUTCOME: Record<string, { label: string; chip: string }> = {
  stopped: { label: "Completed", chip: "chip-ok" },
  engine_failure: { label: "Engine failure", chip: "chip-bad" },
  reset: { label: "Reset", chip: "" },
  engine_switched: { label: "Engine switched", chip: "" },
  server_shutdown: { label: "Interrupted", chip: "" },
  resumed: { label: "Resumed", chip: "chip-on" },   // open again, under the same id
};
export const outcomeOf = (outcome: string | null | undefined) =>
  outcome ? OUTCOME[outcome] ?? { label: outcome.replace(/_/g, " "), chip: "" } : { label: "In progress", chip: "chip-on" };

const DATE = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
export const when = (iso: string) => DATE.format(new Date(iso));
