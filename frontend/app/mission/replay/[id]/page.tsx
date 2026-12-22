"use client";

import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { FileText } from "lucide-react";
import FlightPage from "@/components/FlightPage";
import { supabase } from "@/lib/supabase";
import { isV4Family, modelVersionOf } from "@/lib/timeScale";
import MissionReplay, { type ReplayRow } from "@/components/MissionReplay";

const REPLAY_COLUMNS =
  "time_offset_s, altitude, throttle, airspeed, aoa, engine_rpm, prop_rpm, power_kw, " +
  "fuel_flow, thrust, lift, drag, egt, cht, oil_pressure, oil_temp, vibx, viby, vibz, " +
  "fault_detected, detection_confidence, health_percent, rul_percent_remaining, rul_hours";
// physics v4 rows (backend/dbv4.py) carry both clocks, three more instruments, the
// twin residuals, the AI's component calls and the injected ground truth.
const V4_REPLAY_COLUMNS =
  ", engine_hours, coolant_temp, manifold_pressure_kpa, battery_voltage, margin_min, " +
  "rul_calendar_hours, rul_band_hours, wear_limited, fault_modes, residuals, truth";

type SimMeta = {
  id: number;
  engine_model: string;
  started_at: string;
  ended_at: string | null;
  outcome: string | null;
  model_version: string | null;
  mission?: string | null;
};

export default function MissionReplayPage() {
  const params = useParams();
  const id = Array.isArray(params?.id) ? params.id[0] : params?.id;
  const router = useRouter();

  const [loading, setLoading] = useState(true);
  const [sim, setSim] = useState<SimMeta | null>(null);
  const [rows, setRows] = useState<ReplayRow[]>([]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data: { session } } = await supabase.auth.getSession();
      if (!session) { router.push("/login"); return; }

      // Treat any error/empty as not-found rather than surfacing detail: with RLS
      // on, "exists but not yours" and "does not exist" should look identical.
      const { data: simRow, error } = await supabase
        .from("simulations")
        .select("id, engine_model, started_at, ended_at, outcome, model_version, mission")
        .eq("id", id)
        .single();
      if (cancelled) return;
      if (error || !simRow) { setLoading(false); return; }
      setSim(simRow as SimMeta);

      // RLS policy "select own telemetry" already scopes this via the parent run.
      const { data: logRows } = await supabase
        .from("telemetry_logs")
        .select(isV4Family(simRow.model_version) ? REPLAY_COLUMNS + V4_REPLAY_COLUMNS : REPLAY_COLUMNS)
        .eq("simulation_id", id)
        .order("time_offset_s", { ascending: true });
      if (cancelled) return;
      setRows((logRows as unknown as ReplayRow[]) ?? []);
      setLoading(false);
    })();
    return () => { cancelled = true; };
  }, [id, router]);

  return (
    <FlightPage back={{ href: "/mission", label: "Back to missions" }} title="Mission replay" sim={sim} loading={loading}
      actions={sim && <Link href={`/mission/report/${sim.id}`} className="btn btn-ghost"><FileText size={16} aria-hidden /> Report</Link>}>
      {sim && <MissionReplay rows={rows} modelVersion={modelVersionOf(sim)} />}
    </FlightPage>
  );
}
