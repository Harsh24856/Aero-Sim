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
