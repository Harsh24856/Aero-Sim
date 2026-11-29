import { test, expect } from "./fixtures";

test("acoustic panel: controls, no-tone state, twin rpm", async ({ page, backend }) => {
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 } };
  await page.goto("/simulate?resumed=1");
  await backend.wsConnected;
  const panel = page.getByLabel("Acoustic diagnosis");
  await expect(panel.getByRole("button", { name: "Listen (mic)" })).toBeVisible();
  await expect(panel.getByText("Analyse audio file")).toBeVisible();
  await expect(panel.getByText("no engine tone")).toBeVisible();
  await expect(async () => {
    backend.sendFrame({ time: 1, physics_version: "v5", engine_rpm: 4321 });
    await expect(panel.getByText("Twin expects 4321 rpm")).toBeVisible({ timeout: 1000 });
  }).toPass({ timeout: 15000 });
});
