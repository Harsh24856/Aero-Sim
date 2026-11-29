import { test } from "node:test";
import assert from "node:assert/strict";
import { partGroup, FAULT_GROUP, heatColor, faultGroups } from "../lib/heatmap.ts";

const BLUE = [0.15, 0.35, 1.0];
const YELLOW = [1.0, 0.85, 0.1];
const RED = [1.0, 0.1, 0.05];
const near = (a: number[], b: number[]) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9, `${a} vs ${b}`));

test("partGroup basics", () => {
    assert.equal(partGroup("cylinder_L2"), "cylinder");
    assert.equal(partGroup("turbo_oil_return"), "oil");
    assert.equal(partGroup("turbocharger"), "boost");
    assert.equal(partGroup("case_bolt"), "other");
});

test("partGroup covers real GLB node names", () => {
    const want: Record<string, string> = {
        cylinder: "cylinder_L1 cylinder_L2 cylinder_R1 cylinder_R2 cylinder_left cylinder_right cylinder_head head_body",
        exhaust: "exhaust_header header_flange",
        oil: "oil_pump oil_filter turbo_oil_feed turbo_oil_return",
        ignition: "spark_plug spark_plug_assy plug_cap plug_boot ignition_lead ignition_module coil_pack",
        intake: "air_filter_front filter_element filter_pleat",
        fuel: "carb_body carburettor_front fuel_line fuel_rail fuel_injector injector_cup",
        boost: "turbocharger turbo_center_housing intercooler_core",
        cooling: "coolant_hose coolant_pump cooling_fan",
        prop: "prop_flange prop_shaft prop_drive",
        other: "crankcase case_bolt gearbox_housing",
    };
    for (const [g, names] of Object.entries(want))
        for (const n of names.split(" ")) assert.equal(partGroup(n), g, n);
});

test("FAULT_GROUP keys are exactly the 14 backend fault modes", () => {
    assert.deepEqual(Object.keys(FAULT_GROUP).sort(), [
        "air_filter_fouling", "compression_loss", "valve_leakage", "turbo_degradation", "wastegate_fault",
        "intercooler_fouling", "injector_fouling", "ignition_degradation", "combustion_instability",
        "bearing_wear", "oil_pump_degradation", "oil_degradation", "cooling_degradation", "prop_erosion",
    ].sort());
    assert.equal(FAULT_GROUP.bearing_wear, "oil");
    assert.equal(FAULT_GROUP.injector_fouling, "fuel");
});

test("heatColor", () => {
    near(heatColor(105, 105, 135), BLUE);
    near(heatColor(0, 105, 135), BLUE);
    near(heatColor(120, 105, 135), YELLOW);
    near(heatColor(135, 105, 135), RED);
    near(heatColor(200, 105, 135), RED);
    near(heatColor(112.5, 105, 135), [(0.15 + 1) / 2, (0.35 + 0.85) / 2, (1.0 + 0.1) / 2]);
    near(heatColor(50, 135, 105), BLUE);
    near(heatColor(NaN, 105, 135), BLUE);
});

test("faultGroups", () => {
    assert.deepEqual([...faultGroups(["oil_pump_degradation", "bogus"])], ["oil"]);
    assert.equal(faultGroups(undefined).size, 0);
});
