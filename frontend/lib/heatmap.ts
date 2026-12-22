export type PartGroup =
    | "cylinder" | "exhaust" | "oil" | "ignition" | "intake"
    | "fuel" | "boost" | "cooling" | "prop" | "other";

// Order matters: turbo_oil_* must hit "oil" before turbo* hits "boost".
const RULES: [RegExp, PartGroup][] = [
    [/^(oil_|turbo_oil_)/, "oil"],
    [/^(cylinder|head_)/, "cylinder"],
    [/^(exhaust|header_|silencer|tailpipe|collector_)/, "exhaust"],
    [/^(spark_plug|plug_|ignition|coil_pack)/, "ignition"],
    [/^intake_(port|flange|stud)/, "cylinder"],
    [/^(air_filter|filter_|intake|plenum|throttle|runner_|throat_)/, "intake"],
    [/^(carb|fuel_|injector_)/, "fuel"],
    [/^(turbo|intercooler|wastegate|turbine_|compressor_|charge_|boost_tap)/, "boost"],
    [/^(coolant_|cooling_fan|expansion_tank|fan_)/, "cooling"],
    [/^prop_/, "prop"],
];

export function partGroup(nodeName: string): PartGroup {
    const n = nodeName.toLowerCase();
    return RULES.find(([re]) => re.test(n))?.[1] ?? "other";
}

// Keys mirror backend degradation_v4.FAULT_MODES.
export const FAULT_GROUP: Record<string, PartGroup> = {
    air_filter_fouling: "intake",
    compression_loss: "cylinder",
    valve_leakage: "cylinder",
    turbo_degradation: "boost",
    wastegate_fault: "boost",
    intercooler_fouling: "boost",
    injector_fouling: "fuel",
    ignition_degradation: "ignition",
    combustion_instability: "cylinder",
    bearing_wear: "oil",
    oil_pump_degradation: "oil",
    oil_degradation: "oil",
    cooling_degradation: "cooling",
    prop_erosion: "prop",
};

type RGB = [number, number, number];
const BLUE: RGB = [0.15, 0.35, 1.0];
const YELLOW: RGB = [1.0, 0.85, 0.1];
const RED: RGB = [1.0, 0.1, 0.05];
const mix = (a: RGB, b: RGB, t: number): RGB =>
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** Linear RGB 0..1: blue at/below nominal, yellow at midpoint, red at/above limit. */
export function heatColor(value: number, nominal: number, limit: number): RGB {
    if (!Number.isFinite(value) || !Number.isFinite(nominal) || !Number.isFinite(limit) || limit <= nominal) return [...BLUE];
    const t = Math.min(1, Math.max(0, (value - nominal) / (limit - nominal)));
    return t < 0.5 ? mix(BLUE, YELLOW, t * 2) : mix(YELLOW, RED, t * 2 - 1);
}

export function faultGroups(faultsPresent: string[] | undefined): Set<PartGroup> {
    const s = new Set<PartGroup>();
    for (const f of faultsPresent ?? []) if (Object.hasOwn(FAULT_GROUP, f)) s.add(FAULT_GROUP[f]);
    return s;
}

/** Group of a mesh: the first non-"other" name walking from the node itself up through its ancestors. */
export function groupOfChain(names: string[]): PartGroup {
    for (const n of names) { const g = partGroup(n); if (g !== "other") return g; }
    return "other";
}

/** Heat colour from a normalized margin (1 = nominal, 0 = limit); null when the frame carries none. */
export function marginHeat(margin: number | undefined | null): RGB | null {
    return typeof margin === "number" && Number.isFinite(margin) ? heatColor(1 - margin, 0, 1) : null;
}
