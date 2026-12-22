export type ForecastOption = {
  throttle: number;
  is_current: boolean;
  breach: { limit: string; t_s: number } | null;
  range_km: number | null;
};
export type Forecast = {
  fuel_l: number;
  options: ForecastOption[];
  recommended_throttle: number | null;
  divert: boolean;
  lines: string[];
};

// margins: 1 = nominal, 0 = limit. Trigger before the advisory reaches caution (it can arrive 1 degC from the redline).
export const shouldForecast = (
  severity: string | undefined,
  faultDetected: boolean | undefined,
  margins?: Record<string, number | undefined>,
): boolean =>
  severity === "caution" || severity === "warning" || !!faultDetected ||
  ["cht", "egt", "oil_temp", "oil_press"].some((k) => (margins?.[k] ?? 1) < 0.3);

export const formatClock = (t_s: number): string => `${Math.floor(t_s / 60)} min ${Math.round(t_s % 60)} s`;
