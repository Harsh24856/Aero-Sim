import { test, expect } from "./fixtures";

test("heatmap panel shows a canvas, live CHT and fault groups", async ({ page, backend }) => {
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 } };
  await page.goto("/simulate?resumed=1");
  await backend.wsConnected;
  const panel = page.getByLabel("Engine heatmap");
  await expect(panel.locator("canvas").first()).toBeVisible({ timeout: 30000 });
  // resend until the page has taken the frame (it can arrive before the resumed flight is "started")
  await expect(async () => {
    backend.sendFrame({
      time: 1, physics_version: "v5", engine_rpm: 5100, cht: 187.4, egt: 640, oil_temp: 98,
      margins: { cht: 0.6, egt: 0.7, oil_temp: 0.2, oil_press: 0.9, health_index: 0.2 },
      ai: { status: "ok", faults_present: ["oil_pump_degradation"] },
    });
    await expect(panel.getByText("Oil system — fault")).toBeVisible({ timeout: 1000 });
  }).toPass({ timeout: 15000 });
  await expect(panel.getByText(/lumped CHT/)).toBeVisible();
  await expect(panel.getByText(/187\.4/)).toBeVisible();
});

test("a failing GLB degrades to the text legend; the cockpit survives", async ({ page, backend, consoleErrors }) => {
  await page.route("**/models/uav-engine-914.glb", (r) => r.fulfill({ status: 404, body: "nope" }));
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 } };
  await page.goto("/simulate?resumed=1&engine=Rotax_914_ULF");
  await backend.wsConnected;
  const panel = page.getByLabel("Engine heatmap");
  await expect(panel.getByText("3D view unavailable")).toBeVisible({ timeout: 30000 });
  await expect(panel.getByText(/lumped CHT/)).toBeVisible();
  await expect(page.getByTestId("flight-display")).toBeVisible();
  await expect(page.getByText("This page couldn't load")).toHaveCount(0);
  consoleErrors.length = 0; // the 404 and React's caught-error log are expected here
});
