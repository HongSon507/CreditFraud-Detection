/** 0.12345 -> "12.35%" (default 2 decimals). */
export function formatPercent(value: number, digits = 2): string {
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatAmount(value: number): string {
  return value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

/** Local date and time for display; returns the input if it is not a valid date. */
export function formatDateTime(iso: string): string {
  const time = Date.parse(iso);
  return Number.isFinite(time) ? new Date(time).toLocaleString() : iso;
}

/** Reads a numeric metric from the loosely-typed `test_metrics` object. */
export function readMetric(metrics: Record<string, unknown> | undefined, key: string): number | null {
  const value = metrics?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Chart tick label for a bucket key: "2026-01-01T10" -> "01-01 10:00", "2026-01-01" -> "01-01". */
export function formatBucketLabel(bucket: string): string {
  const [date, hour] = bucket.split("T");
  const shortDate = date.slice(5);
  return hour ? `${shortDate} ${hour}:00` : shortDate;
}
