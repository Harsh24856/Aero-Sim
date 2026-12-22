import { test } from "node:test";
import { readFileSync, readdirSync } from "node:fs";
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
        exhaust: "exhaust_header header_flange silencer_main collector_downpipe tailpipe tailpipe_tip exhaust_collector",
        oil: "oil_pump oil_filter turbo_oil_feed turbo_oil_return",
        ignition: "spark_plug spark_plug_assy plug_cap plug_boot ignition_lead ignition_module coil_pack",
        intake: "air_filter_front filter_element filter_pleat intake intake_plenum plenum_body throttle_body intake_runner runner_flange intake_throat throat_a",
        fuel: "carb_body carburettor_front fuel_line fuel_rail fuel_injector injector_cup",
        boost: "turbocharger turbo_center_housing intercooler_core wastegate_actuator wastegate_rod turbine_housing turbine_inlet compressor_housing compressor_inlet compressor_outlet boost_tap charge_hose_a charge_pipe_1",
        cooling: "coolant_hose coolant_pump cooling_fan expansion_tank expansion_tank_neck expansion_tank_cap expansion_tank_hose fan_blade fan_hub",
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

test("no key part in any real GLB maps to other", () => {
    const dir = new URL("../public/models/", import.meta.url);
    const key = /wastegate|turbine|compressor|silencer|tailpipe|expansion_tank|intercooler|spark_plug|injector|oil_|intake|plenum|throttle|runner_|throat_|charge_|fan_|collector_|boost_tap/;
    let checked = 0;
    for (const f of readdirSync(dir).filter((f) => f.endsWith(".glb") && !f.startsWith("blackout"))) {
        const b = readFileSync(new URL(f, dir));
        const j = JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12)).toString());
        for (const n of (j.nodes ?? []).map((n: { name?: string }) => n.name ?? "")) {
            if (!key.test(n.toLowerCase())) continue;
            checked++;
            assert.notEqual(partGroup(n), "other", `${f}: ${n}`);
        }
    }
    assert.ok(checked > 0);
});

test("intake_port/flange/stud on cylinder heads map to cylinder", () => {
    for (const n of ["intake_port", "intake_flange", "intake_stud"]) assert.equal(partGroup(n), "cylinder", n);
    assert.equal(partGroup("intake_plenum"), "intake");
});

test("groupOfChain uses the first non-other name, self first then ancestors", async () => {
    const { groupOfChain } = await import("../lib/heatmap.ts");
    assert.equal(groupOfChain(["Mesh_12", "cylinder_L2", "root"]), "cylinder");
    assert.equal(groupOfChain(["tailpipe", "Scene"]), "exhaust");
    assert.equal(groupOfChain(["oil_pan", "cylinder_L1"]), "oil");
    assert.equal(groupOfChain(["case_bolt", "Scene"]), "other");
    assert.equal(groupOfChain([]), "other");
});

test("marginHeat: 1 = nominal (blue), 0 = limit (red), missing/NaN = null", async () => {
    const { marginHeat } = await import("../lib/heatmap.ts");
    near(marginHeat(1)!, BLUE);
    near(marginHeat(0)!, RED);
    near(marginHeat(0.5)!, YELLOW);
    assert.equal(marginHeat(undefined), null);
    assert.equal(marginHeat(NaN), null);
});
