/* The four engines, in one place for the catalogue (/engine) and the report (/engine_info).
   Specs: BRP-Rotax sheets. Limits, TBO and fault counts: physics v5 (backend/physics_v5.py
   ENGINE_SPECS). */
export type EngineId = "Rotax_912_ULS" | "Rotax_914_ULF" | "Rotax_915_iS" | "Rotax_916_iS";

export type Engine = {
  id: EngineId;
  short: string;
  name: string;
  induction: string;
  hp: number;
  kw: number;
  massKg: number;
  torqueNm: number;
  rpm: string;
  critAlt: string;
  tbo: string;
  egt: string;
  faults: number;
  fuel: string;
  useCase: string;
  character: string;
  model: string;
  glb: string;
};

export const ENGINES: Engine[] = [
  {
    id: "Rotax_912_ULS", glb: "/models/rotax-style-912-boxer-uav-engine.glb", short: "912 ULS", name: "Rotax 912 ULS", induction: "Naturally aspirated",
    hp: 100, kw: 73.5, massKg: 56.6, torqueNm: 128, rpm: "5,800", critAlt: "None", tbo: "2,000 h", egt: "880 °C",
    faults: 11, fuel: "Dual constant-depression carburettors",
    useCase: "Light, long-endurance airframes where empty weight matters most.",
    character: "Power follows air density. Climb and the engine breathes less air per stroke, so torque falls with altitude. The cleanest case for checking the core RPM, torque and power physics.",
    model: "RPM, throttle and ambient density into a naturally aspirated torque map, then power from torque and speed.",
  },
  {
    id: "Rotax_914_ULF", glb: "/models/uav-engine-914.glb", short: "914 F/UL", name: "Rotax 914 F/UL", induction: "Turbocharged, TCU regulated",
    hp: 115, kw: 84.8, massKg: 64.0, torqueNm: 144, rpm: "5,800", critAlt: "15,000 ft", tbo: "2,000 h", egt: "950 °C",
    faults: 13, fuel: "Dual carburettors with turbo control unit",
    useCase: "Patrol airframes that need sea-level power up to mid altitude.",
    character: "The turbo raises manifold pressure above ambient, so power no longer tracks density until the wastegate runs out of authority at critical altitude.",
    model: "Manifold pressure is a live channel: boost limit, turbo lag and charge heat are modelled, not folded into one power number.",
  },
  {
    id: "Rotax_915_iS", glb: "/models/rotax-style-915-turbo-uav-engine.glb", short: "915 iS", name: "Rotax 915 iS", induction: "Turbocharged and intercooled",
    hp: 141, kw: 104.0, massKg: 82.2, torqueNm: 172, rpm: "5,800", critAlt: "15,000 ft", tbo: "1,200 h", egt: "950 °C",
    faults: 14, fuel: "Redundant electronic fuel injection",
    useCase: "Medium-altitude, long-endurance airframes carrying heavy payloads.",
    character: "The intercooler pulls compression heat out before combustion, which changes charge density and the boost-temperature balance. Redundant EFI meters fuel electronically.",
    model: "Torque and fuel flow from RPM, throttle, altitude, MAP and intake air temperature; brake power computed from torque.",
  },
  {
    id: "Rotax_916_iS", glb: "/models/rotax-916-engine.glb", short: "916 iS", name: "Rotax 916 iS", induction: "Turbocharged high-output",
    hp: 160, kw: 117.0, massKg: 85.8, torqueNm: 193, rpm: "5,800", critAlt: "15,000 ft", tbo: "2,000 h", egt: "950 °C",
    faults: 14, fuel: "Dual redundant EFI",
    useCase: "Maximum climb and payload; the most power per kilogram in the lineup.",
    character: "19 hp more than the 915 iS for 3.6 kg more mass. Same engine schema as the 915, with its own torque and fuel maps and thermal feedback.",
    model: "The shared turbo schema with high-resolution torque and fuel maps, altitude and MAP dependence, and thermal-state feedback.",
  },
];

export const HP_MAX = 160;
export const ppk = (e: Engine) => e.hp / e.massKg;

export const COMPARE_ROWS: [string, (x: Engine) => string][] = [
  ["Power", (x) => `${x.hp} hp · ${x.kw} kW`],
  ["Torque", (x) => `${x.torqueNm} Nm`],
  ["Dry mass", (x) => `${x.massKg} kg`],
  ["Induction", (x) => x.induction],
  ["vs 912", (x) => (x.hp === 100 ? "baseline" : `+${Math.round((x.hp / 100 - 1) * 100)}%`)],
  ["TBO", (x) => x.tbo],
];

/** "Rotax 914 F/UL" for a stored engine_model; an unknown id is shown as it is. */
export const engineName = (id: string) => ENGINES.find((e) => e.id === id)?.name ?? id.replace(/_/g, " ");

/** Each engine's v5 test card, on about 900 held-out flights
 *  (validation_v5/artifacts/<engine>b_specialists). */
export const AI_SCORES: Record<EngineId, { v: Record<string, string>; gates: string; miss?: string }> = {
  Rotax_912_ULS: { v: { det: "0.967", diag: "0.834", sev: "0.082", sensor: "0.901", health: "0.028", rul: "10.9%" }, gates: "5 of 6", miss: "severity bias" },
  Rotax_914_ULF: { v: { det: "0.978", diag: "0.842", sev: "0.073", sensor: "0.898", health: "0.029", rul: "9.3%" }, gates: "6 of 6" },
  Rotax_915_iS: { v: { det: "0.975", diag: "0.808", sev: "0.090", sensor: "0.900", health: "0.030", rul: "10.5%" }, gates: "5 of 6", miss: "severity bias" },
  Rotax_916_iS: { v: { det: "0.971", diag: "0.803", sev: "0.077", sensor: "0.892", health: "0.027", rul: "11.1%" }, gates: "4 of 6", miss: "air-filter recall, severity bias" },
};
