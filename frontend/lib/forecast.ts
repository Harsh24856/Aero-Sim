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

export const shouldForecast = (severity: string | undefined, faultDetected: boolean | undefined): boolean =>
  severity === "caution" || severity === "warning" || !!faultDetected;

export const formatClock = (t_s: number): string => `${Math.floor(t_s / 60)} min ${Math.round(t_s % 60)} s`;
