import { test } from "node:test";
import assert from "node:assert/strict";
import { gateWindow, MIN_CONFIDENCE, MISFIRE_FLAG_WINDOWS } from "../lib/acousticGate.ts";

const T = 0.15;
const ok = { rpm: 3000, confidence: 0.9 };

test("gated off on null or low confidence: no score used, count reset", () => {
  assert.deepEqual(gateWindow(null, 0.9, T, 2), { gated: false, count: 0, flagged: false });
  const low = gateWindow({ rpm: 3000, confidence: MIN_CONFIDENCE - 0.01 }, 0.9, T, 2);
  assert.deepEqual(low, { gated: false, count: 0, flagged: false });
});

test("flags on the 3rd consecutive over-threshold window", () => {
  let c = 0, flagged = false;
  for (let i = 1; i <= MISFIRE_FLAG_WINDOWS; i++) {
    ({ count: c, flagged } = gateWindow(ok, 0.5, T, c));
    assert.equal(flagged, i === 3);
  }
});

test("resets on a below-threshold window", () => {
  const r = gateWindow(ok, 0.05, T, 2);
  assert.deepEqual(r, { gated: true, count: 0, flagged: false });
});
