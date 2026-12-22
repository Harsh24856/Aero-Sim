// The live telemetry frame, and how each instrument and engine input is labelled and shown.
export type RawTelemetry = {
  time?: number; altitude?: number; throttle?: number; airspeed?: number; aoa?: number;
  air_density?: number; torque_available_nm?: number; engine_rpm?: number; prop_rpm?: number;
  prop_torque?: number; power_kw?: number; fuel_flow?: number; thrust?: number; lift?: number;
  drag?: number; thrust_margin?: number; lift_weight_margin?: number; egt?: number; cht?: number;
  oil_pressure?: number; oil_temp?: number; vibx?: number; viby?: number; vibz?: number;
  rpm_fault?: number;
  // Electrical and injection channels (PS section B). Monitored by advisory.py limit checks;
  // deliberately not AI inputs, so they are shown and alarmed, never diagnosed by a model.
  battery_voltage?: number; battery_current?: number; alternator_output?: number;
  injection_timing?: number;
  // physics v4 (backend/twin_v4.py): what the twelve instruments read, plus the engine's
  // own induction and combustion state.
  physics_version?: string; torque_nm?: number; coolant_temp?: number;
  manifold_pressure_kpa?: number; boost_pressure_ratio?: number; ambient_temp_c?: number;
  lambda?: number; knock_retard?: number; wastegate_position?: number; engine_hours?: number;
  // physics v4 inputs to the engine besides the flight controls (twin_v4.DEFAULT_ENV)
  isa_dev_c?: number; qnh_offset_pa?: number; humidity_frac?: number; fuel_octane_mon?: number;
  fuel_ethanol_frac?: number; target_lambda?: number; cooling_airflow_factor?: number;
  electrical_load_a?: number; oil_thermostat_open?: boolean;
};

// The v4 atmosphere, fuel and installation inputs. Ranges are safety.PARAM_LIMITS, which are
// the ranges the training data sampled, so the models never see an engine they weren't trained on.
export const ENGINE_INPUTS: { key: keyof RawTelemetry; label: string; min: number; max: number; step: number; show: (v: number) => string }[] = [
  { key: "isa_dev_c", label: "ISA Dev", min: -30, max: 50, step: 1, show: (v) => `${v > 0 ? "+" : ""}${v.toFixed(0)} °C` },
  { key: "qnh_offset_pa", label: "QNH", min: -2700, max: 2700, step: 100, show: (v) => `${(1013.25 + v / 100).toFixed(0)} hPa` },
  { key: "humidity_frac", label: "Humidity", min: 0, max: 1, step: 0.05, show: (v) => `${Math.round(v * 100)}%` },
  { key: "fuel_octane_mon", label: "Octane", min: 91, max: 100, step: 1, show: (v) => `${v.toFixed(0)} MON` },
  { key: "fuel_ethanol_frac", label: "Ethanol", min: 0, max: 0.1, step: 0.01, show: (v) => `E${Math.round(v * 100)}` },
  { key: "target_lambda", label: "Target λ", min: 0.78, max: 1.02, step: 0.01, show: (v) => v.toFixed(2) },
  { key: "cooling_airflow_factor", label: "Cooling Air", min: 0.65, max: 1.3, step: 0.05, show: (v) => `×${v.toFixed(2)}` },
  { key: "electrical_load_a", label: "Elec Load", min: 3, max: 34, step: 1, show: (v) => `${v.toFixed(0)} A` },
];

// Airspeed is displayed in KNOTS - the unit aircrew, ICAO and real ground
// control stations use. Physics, API and DB stay in m/s; this converts for
// display only.
export function mpsToKnots(mps: number): number { return mps * 1.943844; }
export function knotsToMps(kt: number): number { return kt / 1.943844; }

export const SENSOR_FIELDS: { key: keyof RawTelemetry; label: string; unit: string; decimals?: number; convert?: (v: number) => number }[] = [
  { key: "altitude", label: "Altitude", unit: "m", decimals: 0 },
  { key: "throttle", label: "Throttle", unit: "", decimals: 2 },
  { key: "airspeed", label: "Airspeed", unit: "kt", decimals: 0, convert: mpsToKnots },
  { key: "aoa", label: "AoA", unit: "deg", decimals: 1 },
  { key: "air_density", label: "Air Density", unit: "kg/m3", decimals: 3 },
  { key: "torque_available_nm", label: "Torque Avail", unit: "Nm", decimals: 1 },
  { key: "engine_rpm", label: "Engine RPM", unit: "", decimals: 0 },
  { key: "prop_rpm", label: "Prop RPM", unit: "", decimals: 0 },
  { key: "prop_torque", label: "Prop Torque", unit: "Nm", decimals: 1 },
  { key: "power_kw", label: "Power", unit: "kW", decimals: 1 },
  { key: "fuel_flow", label: "Fuel Flow", unit: "kg/h", decimals: 2 },
  { key: "thrust", label: "Thrust", unit: "N", decimals: 1 },
  { key: "lift", label: "Lift", unit: "N", decimals: 0 },
  { key: "drag", label: "Drag", unit: "N", decimals: 1 },
  { key: "thrust_margin", label: "Thrust Margin", unit: "N", decimals: 1 },
  { key: "lift_weight_margin", label: "Lift/Weight Margin", unit: "N", decimals: 0 },
  { key: "egt", label: "EGT", unit: "C", decimals: 1 },
  { key: "cht", label: "CHT", unit: "C", decimals: 1 },
  { key: "oil_pressure", label: "Oil Pressure", unit: "", decimals: 1 },
  { key: "oil_temp", label: "Oil Temp", unit: "C", decimals: 1 },
  { key: "vibx", label: "Vib X", unit: "", decimals: 3 },
  { key: "viby", label: "Vib Y", unit: "", decimals: 3 },
  { key: "vibz", label: "Vib Z", unit: "", decimals: 3 },
  { key: "rpm_fault", label: "RPM Fault", unit: "", decimals: 0 },
  { key: "battery_voltage", label: "Battery", unit: "V", decimals: 1 },
  { key: "battery_current", label: "Batt Current", unit: "A", decimals: 1 },
  { key: "alternator_output", label: "Alternator", unit: "A", decimals: 1 },
  { key: "injection_timing", label: "Injection", unit: "deg", decimals: 2 },
];

// Physics v4: oil pressure is in bar, torque is brake torque, and the cockpit reads the
// twelve instruments the AI is trained on (plus the induction state that explains them).
export const SENSOR_FIELDS_V4: typeof SENSOR_FIELDS = [
  { key: "altitude", label: "Altitude", unit: "m", decimals: 0 },
  { key: "throttle", label: "Throttle", unit: "", decimals: 2 },
  { key: "airspeed", label: "Airspeed", unit: "kt", decimals: 0, convert: mpsToKnots },
  { key: "aoa", label: "AoA", unit: "deg", decimals: 1 },
  { key: "ambient_temp_c", label: "OAT", unit: "C", decimals: 1 },
  { key: "air_density", label: "Air Density", unit: "kg/m3", decimals: 3 },
  { key: "engine_rpm", label: "Engine RPM", unit: "", decimals: 0 },
  { key: "prop_rpm", label: "Prop RPM", unit: "", decimals: 0 },
  { key: "torque_nm", label: "Torque", unit: "Nm", decimals: 1 },
  { key: "power_kw", label: "Power", unit: "kW", decimals: 1 },
  { key: "manifold_pressure_kpa", label: "MAP", unit: "kPa", decimals: 1 },
  { key: "boost_pressure_ratio", label: "Boost PR", unit: "", decimals: 2 },
  { key: "wastegate_position", label: "Wastegate", unit: "", decimals: 2 },
  { key: "fuel_flow", label: "Fuel Flow", unit: "L/h", decimals: 1 },
  { key: "lambda", label: "Lambda", unit: "", decimals: 2 },
  { key: "knock_retard", label: "Knock Retard", unit: "", decimals: 2 },
  { key: "egt", label: "EGT", unit: "C", decimals: 0 },
  { key: "cht", label: "CHT", unit: "C", decimals: 0 },
  { key: "coolant_temp", label: "Coolant", unit: "C", decimals: 0 },
  { key: "oil_temp", label: "Oil Temp", unit: "C", decimals: 0 },
  { key: "oil_pressure", label: "Oil Press", unit: "bar", decimals: 2 },
  { key: "battery_voltage", label: "Battery", unit: "V", decimals: 2 },
  { key: "vibx", label: "Vib X", unit: "g", decimals: 3 },
  { key: "viby", label: "Vib Y", unit: "g", decimals: 3 },
  { key: "vibz", label: "Vib Z", unit: "g", decimals: 3 },
  { key: "thrust", label: "Thrust", unit: "N", decimals: 0 },
];
