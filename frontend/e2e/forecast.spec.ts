import { test, expect } from "./fixtures";
import { MOCK_API } from "../playwright.config";

const FORECAST = {
  horizon_s: 1200, fuel_l: 60, current_throttle: 0.9,
  options: [
    { throttle: 0.9, is_current: true, breach: { limit: "cht", t_s: 380 }, min_margin: -5, fuel_flow_lph: 30, range_km: null, end: {} },
    { throttle: 0.65, is_current: false, breach: null, min_margin: 12, fuel_flow_lph: 20, range_km: 38, end: {} },
  ],
  recommended_throttle: 0.65, divert: true,
  lines: [
    "At current throttle: CHT redline in 6 min 20 s.",
    "Reduce to 65%: stays under limit, 38 km of range left.",
    "Recommended: 65% power, divert to nearest field.",
  ],
};

test("a warning advisory on a running flight shows the forecast", async ({ page, backend }) => {
  await page.route(`${MOCK_API}/forecast`, (r) => r.fulfill({ json: FORECAST }));
  backend.state = { running: true, params: { altitude: 500, throttle: 0.9, airspeed: 40, aoa: 2, isa_dev_c: 0 }, advisory: { severity: "warning", headline: "CHT high", items: [] } };
  await page.goto("/simulate?resumed=1");
  await backend.wsConnected;
  const panel = page.getByLabel("Forecast");
  // resend until the page has taken the frame (it can arrive before the resumed flight is "started")
  await expect(async () => {
    backend.sendFrame({ time: 1, physics_version: "v5", engine_rpm: 5100, advisory: { severity: "warning", headline: "CHT high", items: [] } });
    await expect(panel.getByText("Recommended: 65% power, divert to nearest field.")).toBeVisible({ timeout: 1000 });
  }).toPass({ timeout: 15000 });
  await expect(panel.getByText("Assumes 60 L on board")).toBeVisible();
  backend.sendFrame({ time: 2, physics_version: "v5", engine_rpm: 5100, advisory: { severity: "nominal", headline: "", items: [] } });
  await expect(panel.getByText("Recommended: 65% power, divert to nearest field.")).toHaveCount(0);
});
