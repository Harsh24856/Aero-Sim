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

test("a stale mic denial does not tear down a newer file session", async ({ page, backend }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: () => new Promise((_, rej) => setTimeout(() => rej(new DOMException("denied", "NotAllowedError")), 1500)) },
    });
  });
  await page.goto("/simulate?resumed=1");
  await backend.wsConnected;
  const panel = page.getByLabel("Acoustic diagnosis");
  await panel.getByRole("button", { name: "Listen (mic)" }).click();
  // 1 s of 440 Hz mono 8-bit WAV
  const n = 8000, h = Buffer.alloc(44);
  h.write("RIFF", 0); h.writeUInt32LE(36 + n, 4); h.write("WAVEfmt ", 8); h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22); h.writeUInt32LE(8000, 24); h.writeUInt32LE(8000, 28);
  h.writeUInt16LE(1, 32); h.writeUInt16LE(8, 34); h.write("data", 36); h.writeUInt32LE(n, 40);
  const pcm = Buffer.from(Array.from({ length: n }, (_, i) => 128 + Math.round(100 * Math.sin((2 * Math.PI * 440 * i) / 8000))));
  await panel.locator('input[type="file"]').setInputFiles({ name: "t.wav", mimeType: "audio/wav", buffer: Buffer.concat([h, pcm]) });
  await expect(panel.getByRole("button", { name: "Stop" })).toBeVisible();
  await page.waitForTimeout(2000); // past the stale denial
  await expect(panel.getByText("Microphone blocked")).toHaveCount(0);
});

test("a failed decode closes its AudioContext", async ({ page, backend }) => {
  await page.addInitScript(() => {
    const W = window as unknown as { AudioContext: typeof AudioContext; __ctxs: AudioContext[] };
    W.__ctxs = [];
    const Orig = W.AudioContext;
    W.AudioContext = class extends Orig { constructor(...a: ConstructorParameters<typeof AudioContext>) { super(...a); W.__ctxs.push(this); } };
  });
  await page.goto("/simulate?resumed=1");
  await backend.wsConnected;
  const panel = page.getByLabel("Acoustic diagnosis");
  await panel.locator('input[type="file"]').setInputFiles({ name: "bad.wav", mimeType: "audio/wav", buffer: Buffer.from([1, 2, 3, 4, 5]) });
  await expect(panel.getByText("Could not decode that audio file")).toBeVisible();
  await expect(async () => {
    const states = await page.evaluate(() => (window as unknown as { __ctxs: AudioContext[] }).__ctxs.map((c) => c.state));
    expect(states.length).toBeGreaterThan(0);
    expect(states.every((s) => s === "closed")).toBe(true);
  }).toPass({ timeout: 5000 });
});
