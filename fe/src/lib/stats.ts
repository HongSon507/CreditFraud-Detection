import type { HistoryRecord } from "./types";

export interface Summary {
  total: number;
  frauds: number;
  fraudRate: number;
}

export interface Bucket {
  bucket: string;
  legit: number;
  fraud: number;
}

const HOUR_MS = 3_600_000;
const HOURLY_SPAN_LIMIT_MS = 48 * HOUR_MS;

export function summarize(records: readonly HistoryRecord[]): Summary {
  const total = records.length;
  const frauds = records.filter((record) => record.isFraud).length;
  return { total, frauds, fraudRate: total === 0 ? 0 : frauds / total };
}

/** Groups records per hour (span <= 48h) or per day, oldest bucket first. Buckets are UTC. */
export function bucketByTime(records: readonly HistoryRecord[]): Bucket[] {
  const times = records.map((record) => Date.parse(record.ts)).filter(Number.isFinite);
  if (times.length === 0) return [];

  const span = Math.max(...times) - Math.min(...times);
  const hourly = span <= HOURLY_SPAN_LIMIT_MS;
  const keyLength = hourly ? 13 : 10; // "YYYY-MM-DDTHH" or "YYYY-MM-DD"

  const buckets = new Map<string, Bucket>();
  for (const record of records) {
    const time = Date.parse(record.ts);
    if (!Number.isFinite(time)) continue;
    const key = new Date(time).toISOString().slice(0, keyLength);
    const entry = buckets.get(key) ?? { bucket: key, legit: 0, fraud: 0 };
    if (record.isFraud) entry.fraud += 1;
    else entry.legit += 1;
    buckets.set(key, entry);
  }
  return [...buckets.values()].sort((a, b) => a.bucket.localeCompare(b.bucket));
}
