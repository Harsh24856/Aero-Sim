// Acoustic RPM + misfire estimation from a magnitude spectrum. Pure; no DOM.

// Calibration knob: tune on real run-up audio. Dead-cylinder synthetic scores span 0.25-0.53, clean ~0.001.
export const MISFIRE_THRESHOLD = 0.15;

export function firingHz(rpm: number, cylinders: number): number {
  return ((rpm / 60) * cylinders) / 2;
}

/** Radix-2 FFT of real input; returns n/2 linear magnitudes. n must be a power of 2. */
export function fft(re: Float32Array): Float32Array {
  const n = re.length;
  const r = Float64Array.from(re);
  const im = new Float64Array(n);
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const t = r[i]; r[i] = r[j]; r[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const a = i + k, b = a + len / 2;
        const xr = r[b] * wr - im[b] * wi, xi = r[b] * wi + im[b] * wr;
        r[b] = r[a] - xr; im[b] = im[a] - xi;
        r[a] += xr; im[a] += xi;
      }
    }
  }
  const out = new Float32Array(n / 2);
  for (let i = 0; i < out.length; i++) out[i] = Math.hypot(r[i], im[i]);
  return out;
}

/** Max magnitude within ±1 bin of freq (absorbs frequency resolution). */
function peakAt(mag: Float32Array, hz: number, binHz: number): number {
  const c = Math.round(hz / binHz);
  let m = 0;
  for (let b = c - 1; b <= c + 1; b++) if (b >= 0 && b < mag.length && mag[b] > m) m = mag[b];
  return m;
}

export function estimateRpm(
  mag: Float32Array, sampleRate: number, fftSize: number, cylinders: number,
  rpmMin = 1200, rpmMax = 6200,
): { rpm: number; confidence: number } | null {
  const binHz = sampleRate / fftSize;
  const sorted = Float32Array.from(mag).sort();
  const median = sorted[sorted.length >> 1] ?? 0;
  if (!(median > 0)) return null; // silence / empty
  let best = 0;
  const scored: [number, number][] = [];
  for (let rpm = rpmMin; rpm <= rpmMax; rpm += 10) {
    const f = firingHz(rpm, cylinders);
    // The fundamental must carry real energy: rejects rpm/2 candidates (empty f/2 bin).
    if (peakAt(mag, f, binHz) < 3 * median) continue;
    let s = 0;
    for (let h = 1; h <= 4; h++) s += peakAt(mag, f * h, binHz);
    s /= 4; // mean per harmonic, comparable to a single-bin median
    scored.push([rpm, s]);
    if (s > best) best = s;
  }
  if (!(best > 3 * median)) return null;
  // Fold 3x/2x multiples back: their harmonics are a subset of the true comb, so they can win on envelope.
  let bestRpm = scored.find(([, s]) => s === best)![0];
  // Ratio of a comb's own harmonics (h not a multiple of d) to the ones it shares with a comb d times higher.
  const ownVsShared = (rpm: number, d: number) => {
    const f = firingHz(rpm, cylinders);
    let own = 0, shared = 0, nOwn = 0, nShared = 0;
    for (let h = 1; h <= 4; h++) {
      const pk = peakAt(mag, f * h, binHz);
      if (h % d === 0) { shared += pk; nShared++; } else { own += pk; nOwn++; }
    }
    return nShared && nOwn && shared > 0 ? own / nOwn / (shared / nShared) : Infinity;
  };
  const near = (target: number, tol: number, minScore: number) =>
    scored.filter(([r, s]) => Math.abs(r - target) <= tol && s >= minScore)
      .reduce<[number, number] | null>((x, y) => (!x || y[1] > x[1] ? y : x), null);
  // A dead cylinder adds odd cycle harmonics, so rpm/2 or rpm/4 can out-score the truth. If our odd
  // harmonics are weak next to the shared ones, the higher comb is the real firing frequency.
  let moved = false;
  for (const d of [4, 3, 2]) {
    const up = near(bestRpm * d, 40 * d, 0.4 * best) // low-comb error scales by d;
    if (up && ownVsShared(bestRpm, d) < 0.7) { bestRpm = up[0]; moved = true; break; }
  }
  // Conversely a 3x/2x multiple can win on envelope; fold down only if the sub-multiple's own harmonics are strong.
  if (!moved) for (const d of [3, 2]) {
    const sub = near(bestRpm / d, 20, 0.7 * best);
    if (sub && ownVsShared(sub[0], d) >= 0.7) { bestRpm = sub[0]; break; }
  }
  return { rpm: bestRpm, confidence: 1 - (3 * median) / best };
}

export function misfireScore(
  mag: Float32Array, sampleRate: number, fftSize: number, rpm: number, cylinders: number,
): number {
  const binHz = sampleRate / fftSize;
  const cycleHz = rpm / 120;
  // f_fire = cylinders * cycleHz, so k multiples of `cylinders` are firing harmonics.
  let off = 0, total = 0;
  for (let k = 1; k <= 2 * cylinders; k++) {
    const p = peakAt(mag, k * cycleHz, binHz);
    const e = p * p;
    total += e;
    if (k % cylinders !== 0) off += e;
  }
  return total > 0 ? off / total : 0;
}
