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
