import { test } from "node:test";
import assert from "node:assert/strict";
import { throttle } from "../lib/throttle.ts";

test("throttle runs at once, then at most once per interval, ending on the newest value", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const seen: number[] = [];
  const push = throttle<number>(100, (v) => seen.push(v));
  push(1); push(2); push(3);
  assert.deepEqual(seen, [1]);
  t.mock.timers.tick(100);
  assert.deepEqual(seen, [1, 3]);
  t.mock.timers.tick(500);
  assert.deepEqual(seen, [1, 3]);
  push(4); push(5); push.cancel();
  t.mock.timers.tick(500);
  assert.deepEqual(seen, [1, 3, 4]);
});
