import { test } from "node:test";
import assert from "node:assert/strict";
import { firingHz, estimateRpm, misfireScore, MISFIRE_THRESHOLD, fft } from "../lib/acoustic.ts";

const SR = 48000;
const N = 16384;
const CYL = 4;

function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

/** 1 s of 8 ms decaying bursts at f_fire; every `skipEvery`-th pulse removed; noise at snrDb. */
function synth(rpm: number, snrDb: number | null, skipEvery = 0, seed = 1): Float32Array {
  const x = new Float32Array(SR);
  const period = SR / firingHz(rpm, CYL);
  const burst = Math.round(0.008 * SR);
  for (let p = 0, t = 0; t < SR; p++, t = Math.round(p * period)) {
    if (skipEvery && p % skipEvery === skipEvery - 1) continue;
    for (let i = 0; i < burst && t + i < SR; i++) x[t + i] += Math.exp((-5 * i) / burst) * Math.sin(2 * Math.PI * 70 * i / SR);
  }
  if (snrDb !== null) {
    let pw = 0;
    for (const v of x) pw += v * v;
    pw /= SR;
    const sigma = Math.sqrt(pw / 10 ** (snrDb / 10));
    const r = mulberry32(seed);
    for (let i = 0; i < SR; i++) x[i] += sigma * gauss(r);
  }
  return x;
}
function spectrum(x: Float32Array): Float32Array {
  const w = new Float32Array(N);
  for (let i = 0; i < N; i++) w[i] = (x[i] ?? 0) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)));
  return fft(w);
}

test("firingHz = rpm/60 * cyl/2", () => {
  assert.ok(Math.abs(firingHz(5000, 4) - 166.6666666) < 1e-4);
});

test("estimateRpm recovers 4200 rpm in 10 dB noise (octave-safe)", () => {
  const r = estimateRpm(spectrum(synth(4200, 10)), SR, N, CYL);
  assert.ok(r, "expected an estimate");
  console.log("rpm err", r.rpm - 4200, "conf", r.confidence);
  assert.ok(Math.abs(r.rpm - 4200) <= 60);
  assert.ok(r.confidence > 0);
});

test("estimateRpm recovers other speeds", () => {
  for (const rpm of [2000, 3000, 5500]) {
    const r = estimateRpm(spectrum(synth(rpm, 10, 0, 7)), SR, N, CYL);
    assert.ok(r && Math.abs(r.rpm - rpm) <= 60, `rpm ${rpm} got ${r?.rpm}`);
  }
});

test("misfireScore separates clean from one dead cylinder", () => {
  const clean = misfireScore(spectrum(synth(4200, 10)), SR, N, 4200, CYL);
  const dead = misfireScore(spectrum(synth(4200, 10, 4)), SR, N, 4200, CYL);
  console.log("misfire clean", clean, "dead", dead);
  assert.ok(clean < MISFIRE_THRESHOLD);
  assert.ok(dead > MISFIRE_THRESHOLD);
  assert.ok(clean >= 0 && dead <= 1);
});

test("noise only returns null for many seeds", () => {
  for (let s = 1; s <= 20; s++) {
    const r = mulberry32(s);
    const x = new Float32Array(SR);
    for (let i = 0; i < SR; i++) x[i] = gauss(r);
    assert.equal(estimateRpm(spectrum(x), SR, N, CYL), null, `seed ${s}`);
  }
});

test("silence returns null and misfireScore is finite", () => {
  const s = spectrum(new Float32Array(SR));
  assert.equal(estimateRpm(s, SR, N, CYL), null);
  assert.equal(misfireScore(s, SR, N, 4200, CYL), 0);
});
