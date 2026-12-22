import { test, expect } from "./fixtures";
import { MOCK_API } from "../playwright.config";

test("copilot answers grounded questions and survives a failed one", async ({ page }) => {
  await page.route(`${MOCK_API}/copilot`, (r) => r.fulfill({
    json: { answer: "Oil pressure 2.1 bar, down 18% over 40 min.", source: "groq", context: {} },
  }));
  await page.goto("/simulate");
  const panel = page.getByLabel("Copilot");
  const input = panel.getByRole("textbox", { name: "Ask the engine" });
  await expect(input).toBeVisible();
  await input.fill("Why is oil pressure dropping?");
  await input.press("Enter");
  await expect(panel.getByText("Oil pressure 2.1 bar, down 18% over 40 min.")).toBeVisible();
  await expect(panel.getByText("grounded in live data")).toBeVisible();

  await page.unroute(`${MOCK_API}/copilot`);
  await page.route(`${MOCK_API}/copilot`, (r) => r.fulfill({ status: 500, json: { detail: "boom" } }));
  await input.fill("Can I fly today?");
  await input.press("Enter");
  await expect(panel.getByText("Copilot unavailable")).toBeVisible();
  await expect(panel.getByText("Oil pressure 2.1 bar, down 18% over 40 min.")).toBeVisible();
});

test("a suggestion chip asks its question and local answers are badged offline", async ({ page }) => {
  let asked = "";
  await page.route(`${MOCK_API}/copilot`, (r) => {
    asked = r.request().postDataJSON().question;
    return r.fulfill({ json: { answer: "Looks fine.", source: "local", context: {} } });
  });
  await page.goto("/simulate");
  await page.getByLabel("Copilot").getByRole("button", { name: "Can I fly today?" }).click();
  await expect(page.getByLabel("Copilot").getByText("offline answer")).toBeVisible();
  expect(asked).toBe("Can I fly today?");
});
