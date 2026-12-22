import type { ModelVersion } from "@/lib/timeScale";

const BADGE: Record<ModelVersion, { label: string; title: string }> = {
  v5: { label: "v5", title: "Physics v5: 14 instruments, one specialist network per question, fault families, effective severity. RUL in real engine hours." },
  v4: { label: "v4", title: "Physics v4: component-level faults, on-board healthy twin. RUL in real engine hours, which advance on the run's life scale." },
  v3: { label: "v3", title: "Physics v3: RUL in real engine hours against TBO." },
  v2: { label: "Legacy", title: "Physics v2: RUL on the compressed simulated timescale. Do not compare its numbers with later runs." },
};

/** Which physics generation a run was recorded on. */
export default function ModelBadge({ version }: { version: ModelVersion }) {
  const b = BADGE[version];
  return <span title={b.title} className="chip ml-2 align-middle">{b.label}</span>;
}
