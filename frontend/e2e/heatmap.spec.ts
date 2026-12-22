import { test, expect } from "./fixtures";

test("heatmap panel shows a canvas, live CHT and fault groups", async ({ page, backend }) => {
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 } };
  await page.goto("/simulate?resumed=1");
  await backend.wsConnected;
  const panel = page.getByLabel("Engine heatmap");
  await panel.scrollIntoViewIfNeeded(); // the 3D view mounts when it comes near the screen
  await expect(panel.locator("canvas").first()).toBeVisible({ timeout: 30000 });
  // resend until the page has taken the frame (it can arrive before the resumed flight is "started")
  await expect(async () => {
    backend.sendFrame({
      time: 1, physics_version: "v5", engine_rpm: 5100, cht: 187.4, egt: 640, oil_temp: 98,
      margins: { cht: 0.6, egt: 0.7, oil_temp: 0.2, oil_press: 0.9, health_index: 0.2 },
      ai: { status: "ok", faults_present: ["oil_pump_degradation"] },
    });
    await expect(panel.getByText("Oil system: fault")).toBeVisible({ timeout: 1000 });
  }).toPass({ timeout: 15000 });
  await expect(panel.getByText(/lumped CHT/)).toBeVisible();
  await expect(panel.getByText(/187\.4/)).toBeVisible();
});

const GLB_ERRORS = (e: string) => e.startsWith("Failed to load resource") || e.includes("uav-engine-914.glb");

test("a failing GLB degrades to the text legend; the cockpit survives", async ({ page, backend, consoleErrors }) => {
  await page.route("**/models/uav-engine-914.glb", (r) => r.fulfill({ status: 404, body: "nope" }));
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 } };
  await page.goto("/simulate?resumed=1&engine=Rotax_914_ULF");
  await backend.wsConnected;
  const panel = page.getByLabel("Engine heatmap");
  await panel.scrollIntoViewIfNeeded(); // the 3D view mounts when it comes near the screen
  await expect(panel.getByText("3D view unavailable")).toBeVisible({ timeout: 30000 });
  await expect(async () => {
    backend.sendFrame({ time: 1, physics_version: "v5", engine_rpm: 5100, cht: 187.4, egt: 640, oil_temp: 98 });
    await expect(panel.getByText(/187\.4/)).toBeVisible({ timeout: 1000 });
  }).toPass({ timeout: 15000 });
  await expect(panel.getByText(/lumped CHT/)).toBeVisible();
  await expect(page.getByTestId("flight-display")).toBeVisible();
  await expect(page.getByText("This page couldn't load")).toHaveCount(0);
  const rest = consoleErrors.filter((e) => !GLB_ERRORS(e));
  consoleErrors.length = 0;
  expect(rest, "unexpected console errors").toEqual([]);
});

test("no WebGL: the heatmap shows the note and legend without mounting a canvas", async ({ page, backend, consoleErrors }) => {
  await page.addInitScript(() => {
    const orig = HTMLCanvasElement.prototype.getContext;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...a: any[]) {
      return type === "webgl" || type === "webgl2" ? null : (orig as any).call(this, type, ...a);
    } as typeof orig;
  });
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 } };
  await page.goto("/simulate?resumed=1&engine=Rotax_914_ULF");
  await backend.wsConnected;
  const panel = page.getByLabel("Engine heatmap");
  await panel.scrollIntoViewIfNeeded(); // the 3D view mounts when it comes near the screen
  await expect(panel.getByText("3D view unavailable")).toBeVisible({ timeout: 30000 });
  await expect(panel.locator("canvas")).toHaveCount(0);
  await expect(panel.getByText(/lumped CHT/)).toBeVisible();
  await expect(page.getByTestId("flight-display")).toBeVisible();
  // The page's other 3D views legitimately throw "Error creating WebGL context" here; the heatmap
  // cannot be a source (zero canvases above). Anything else is a real error.
  const rest = consoleErrors.filter((e) => !e.includes("Error creating WebGL context"));
  consoleErrors.length = 0;
  expect(rest, "unexpected console errors").toEqual([]);
});
