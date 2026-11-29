import { test } from "node:test";
import assert from "node:assert/strict";
import { shouldForecast, formatClock } from "../lib/forecast.ts";

test("shouldForecast triggers on caution/warning or a detected fault", () => {
  assert.equal(shouldForecast("advisory", false), false);
  assert.equal(shouldForecast("nominal", undefined), false);
  assert.equal(shouldForecast("caution", false), true);
  assert.equal(shouldForecast("warning", undefined), true);
  assert.equal(shouldForecast(undefined, true), true);
});

test("formatClock renders minutes and seconds", () => {
  assert.equal(formatClock(380), "6 min 20 s");
  assert.equal(formatClock(59), "0 min 59 s");
});

test("shouldForecast triggers when any margin drops below 0.3", () => {
  assert.equal(shouldForecast("nominal", false, { cht: 0.29 }), true);
  assert.equal(shouldForecast("nominal", false, { oil_press: 0.1 }), true);
  assert.equal(shouldForecast("nominal", false, { cht: 0.3, egt: 0.8, oil_temp: 0.5, oil_press: 0.9, health_index: 0.1 }), false);
  assert.equal(shouldForecast("nominal", false, {}), false);
  assert.equal(shouldForecast("nominal", false, undefined), false);
});
