// Gate + consecutive-window logic for the misfire flag. Pure; no DOM.
// misfireScore is ~0.9 on pure noise, so it only counts when a tone was found with real confidence.
export const MIN_CONFIDENCE = 0.5;
export const MISFIRE_FLAG_WINDOWS = 3;

export function gateWindow(
  est: { rpm: number; confidence: number } | null,
  score: number, threshold: number, count: number,
): { gated: boolean; count: number; flagged: boolean } {
  const gated = est !== null && est.confidence >= MIN_CONFIDENCE;
  const next = gated && score > threshold ? count + 1 : 0;
  return { gated, count: next, flagged: next >= MISFIRE_FLAG_WINDOWS };
}
